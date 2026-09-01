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
    from rvu.models.unet import UNet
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

    model = UNet(
        base_channels=cfg.model.base_channels,
        depth=cfg.model.depth,
        dropout=cfg.model.dropout,
    )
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
