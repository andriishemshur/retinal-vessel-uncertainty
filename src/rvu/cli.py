"""Command line entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from rvu.config import ExperimentConfig, load_config
from rvu.data.hrf import HRFImage, discover, groups_of
from rvu.data.splits import Split, assert_disjoint, holdout_test, split_images_stratified
from rvu.runs import new_run_id, write_manifest

app = typer.Typer(add_completion=False, help="Retinal vessel segmentation under label scarcity.")
console = Console()

ConfigPath = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]


@app.command()
def splits(config: ConfigPath) -> None:
    """Show the split this config produces, without training anything.

    Run this first on a new machine: it proves the dataset is where the config
    says it is, that every image has its annotation and mask, and that the
    partition is balanced -- before an hour of training discovers otherwise.
    """
    cfg = load_config(config)
    images, split, test_ids = _partition(cfg)
    groups = groups_of(images)

    parts = {
        "train (labeled)": split.train_labeled,
        "train (unlabeled)": split.train_unlabeled,
        "val": split.val,
        "test (held out)": test_ids,
    }

    table = Table(title=f"{cfg.name} — {len(images)} images from {cfg.data.root}")
    table.add_column("split")
    table.add_column("n", justify="right")
    for group in sorted(set(groups.values())):
        table.add_column(group, justify="right")

    for label, ids in parts.items():
        counts = [
            str(sum(1 for i in ids if groups[i] == g)) for g in sorted(set(groups.values()))
        ]
        table.add_row(label, str(len(ids)), *counts)
    console.print(table)

    covered = set().union(*(set(v) for v in parts.values()))
    if covered != set(images):
        raise typer.Exit(code=1)
    console.print("[green]every image is accounted for, and no split overlaps another[/green]")


def _partition(cfg: ExperimentConfig) -> tuple[dict[str, HRFImage], Split, tuple[str, ...]]:
    """Discover the dataset and reproduce the split for this config."""
    images = discover(cfg.data.root)
    groups = groups_of(images)
    dev_ids, test_ids = holdout_test(
        groups, test_fraction=cfg.data.test_fraction, seed=cfg.data.split_seed
    )
    split = split_images_stratified(
        {i: groups[i] for i in dev_ids},
        val_fraction=cfg.data.val_fraction,
        n_labeled=cfg.data.n_labeled,
        seed=cfg.data.split_seed,
    )
    assert_disjoint(split)
    return images, split, test_ids


@app.command()
def train(
    config: ConfigPath,
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
) -> None:
    """Train a model and evaluate the best checkpoint on the held-out test set."""
    import torch

    from rvu.evaluation import format_summary, predict_all, score, select_threshold
    from rvu.models.factory import build_model
    from rvu.seeding import seed_everything
    from rvu.training.loop import train as run_training

    cfg = load_config(config)
    seed_everything(cfg.seed)
    images, split, test_ids = _partition(cfg)

    run_dir = runs_dir / new_run_id(cfg.name)
    write_manifest(
        run_dir,
        config=cfg,
        splits={
            "train_labeled": split.train_labeled,
            "train_unlabeled": split.train_unlabeled,
            "val": split.val,
            "test": test_ids,
        },
    )
    console.print(f"[bold]{cfg.name}[/bold] -> {run_dir}")

    model = build_model(cfg.model)
    outcome = run_training(
        model,
        cfg,
        [images[i] for i in split.train_labeled],
        [images[i] for i in split.val],
        run_dir=run_dir,
        device=device,
    )
    console.print(
        f"best epoch {outcome.best_epoch} with validation Dice {outcome.best_val_dice:.4f}"
    )

    state = torch.load(outcome.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    # The decision threshold is chosen on VALIDATION. Choosing it on the test set
    # would be tuning on test -- the exact mistake this project exists to avoid,
    # and the easiest one to make by accident, since the code path looks the same.
    threshold, sweep = cfg.eval.threshold, []
    if cfg.eval.tune_threshold:
        val_predictions = predict_all(
            model,
            [images[i] for i in split.val],
            device=device,
            tile=cfg.eval.tile,
            overlap=cfg.eval.overlap,
        )
        threshold, sweep = select_threshold(val_predictions, seed=cfg.seed)
        console.print(f"threshold {threshold:.2f} chosen on the validation set")

    # The test set is touched exactly once, here, with the selected checkpoint
    # and the threshold already fixed.
    result = score(
        predict_all(
            model,
            [images[i] for i in test_ids],
            device=device,
            tile=cfg.eval.tile,
            overlap=cfg.eval.overlap,
        ),
        threshold=threshold,
        seed=cfg.seed,
    )
    console.print(format_summary(result))

    write_manifest(
        run_dir,
        config=cfg,
        splits={
            "train_labeled": split.train_labeled,
            "train_unlabeled": split.train_unlabeled,
            "val": split.val,
            "test": test_ids,
        },
        metrics={"test": result.to_dict(), "best_val_dice": outcome.best_val_dice},
        extra={
            "best_epoch": outcome.best_epoch,
            "threshold": threshold,
            "threshold_sweep_on_val": sweep,
        },
    )
    console.print(f"[green]metrics written to {run_dir / 'manifest.json'}[/green]")


@app.command()
def queue(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
    skip_done: Annotated[bool, typer.Option("--skip-done/--rerun")] = True,
) -> None:
    """Run every config in a directory, in filename order, and keep going on failure.

    Written for unattended overnight runs: one arm crashing must not cost the
    other five. Completed arms are skipped by default, so re-running the queue
    after a crash resumes instead of starting over.
    """
    import json
    import traceback

    configs = sorted(directory.glob("*.yaml"))
    if not configs:
        console.print(f"[red]no .yaml configs in {directory}[/red]")
        raise typer.Exit(code=1)

    done: set[str] = set()
    if skip_done:
        for path in runs_dir.glob("*/manifest.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("metrics", {}).get("test"):
                done.add(str(data["config"]["name"]))

    outcomes: list[tuple[str, str]] = []
    for path in configs:
        name = load_config(path).name
        if name in done:
            console.print(f"[dim]skipping {name} — already has test metrics[/dim]")
            outcomes.append((name, "skipped"))
            continue

        console.rule(f"[bold]{path.name}")
        try:
            train(config=path, runs_dir=runs_dir, device=device)
            outcomes.append((name, "ok"))
        except Exception:
            console.print(f"[red]{name} failed[/red]")
            console.print(traceback.format_exc())
            outcomes.append((name, "FAILED"))

    console.rule("[bold]queue finished")
    table = Table()
    table.add_column("arm")
    table.add_column("outcome")
    for name, outcome in outcomes:
        colour = {"ok": "green", "FAILED": "red"}.get(outcome, "dim")
        table.add_row(name, f"[{colour}]{outcome}[/{colour}]")
    console.print(table)
    if any(outcome == "FAILED" for _, outcome in outcomes):
        raise typer.Exit(code=1)


@app.command()
def compare(
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    metric: Annotated[str, typer.Option("--metric")] = "dice",
) -> None:
    """Table every finished run side by side, overall and per clinical group.

    Reported per group as well as overall, because the baseline showed a 7.6-point
    gap between healthy and pathological retinas (p = 0.002). An aggregate number
    can improve while the pathological images -- the ones the task exists for --
    do not move at all.
    """
    import json

    from rvu.analysis import summarize_by_group

    manifests = []
    for path in sorted(runs_dir.glob("*/manifest.json")):
        data = json.loads(path.read_text())
        if data.get("metrics", {}).get("test"):
            manifests.append(data)
    if not manifests:
        console.print("[red]no finished runs found[/red]")
        raise typer.Exit(code=1)

    groups = sorted({row["group"] for row in manifests[0]["metrics"]["test"]["per_image"]})
    table = Table(title=f"{metric} across arms")
    table.add_column("arm")
    table.add_column("overall", justify="right")
    table.add_column("95% CI", justify="right")
    for group in groups:
        table.add_column(group, justify="right")
    table.add_column("thr", justify="right")

    for data in manifests:
        test = data["metrics"]["test"]
        stats = test["summary"][metric]
        by_group = {s.group: s for s in summarize_by_group(test["per_image"], metric=metric)}
        threshold = data.get("extra", {}).get("threshold")
        table.add_row(
            data["config"]["name"],
            f"{stats['mean']:.4f}",
            f"[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}]",
            *[f"{by_group[g].mean:.4f}" if g in by_group else "-" for g in groups],
            f"{threshold:.2f}" if isinstance(threshold, (int, float)) else "-",
        )
    console.print(table)
    console.print(
        "\n[dim]Overlapping intervals mean the arms are indistinguishable on this data. "
        "With 12 test images that will be true more often than not.[/dim]"
    )


@app.command()
def report(
    manifest_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    metric: Annotated[str, typer.Option("--metric")] = "dice",
) -> None:
    """Break a finished run down by clinical group and test whether the gap is real.

    The aggregate score is the least informative thing a run produces. A model at
    0.80 overall that is 0.85 on healthy retinas and 0.78 on diseased ones is
    worst exactly where the task matters, and no single number will say so.
    """
    import json

    from rvu.analysis import permutation_test, summarize_by_group

    data = json.loads(manifest_path.read_text())
    rows = data.get("metrics", {}).get("test", {}).get("per_image")
    if not rows:
        console.print("[red]this manifest has no per-image test metrics[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"{data['run_id']} — {metric} by clinical group")
    for column in ("group", "n", "mean", "min", "max"):
        table.add_column(column, justify="right" if column != "group" else "left")
    for summary in summarize_by_group(rows, metric=metric):
        table.add_row(
            summary.group,
            str(summary.n),
            f"{summary.mean:.4f}",
            f"{summary.minimum:.4f}",
            f"{summary.maximum:.4f}",
        )
    console.print(table)

    console.print("\n[bold]exact permutation test, each group against the rest[/bold]")
    for group in sorted({row["group"] for row in rows}):
        console.print("  " + permutation_test(rows, group, metric=metric).describe())

    worst = sorted(rows, key=lambda row: row[metric])[:3]
    console.print("\n[bold]hardest images[/bold]")
    for row in worst:
        console.print(
            f"  {row['image_id']:<10} dice={row['dice']:.4f}  cldice={row['cl_dice']:.4f}"
        )


@app.command()
def manifest(
    config: ConfigPath,
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Write a run manifest for this config without training. Useful for a dry run."""
    cfg = load_config(config)
    _, split, test_ids = _partition(cfg)
    path = write_manifest(
        runs_dir / new_run_id(cfg.name),
        config=cfg,
        splits={
            "train_labeled": split.train_labeled,
            "train_unlabeled": split.train_unlabeled,
            "val": split.val,
            "test": test_ids,
        },
    )
    console.print(f"wrote {path}")


if __name__ == "__main__":
    app()
