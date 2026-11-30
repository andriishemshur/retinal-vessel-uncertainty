"""Command line entry points."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import numpy as np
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
    seed_everything(cfg.seed, deterministic=cfg.train.deterministic)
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
    unlabeled_dataset = None
    if cfg.semi.enabled:
        from rvu.semisupervised.dataset import PseudoPatchDataset

        if cfg.semi.pseudo_dir is None:
            console.print("[red]semi.enabled is set but semi.pseudo_dir is not[/red]")
            raise typer.Exit(code=1)
        unlabeled_dataset = PseudoPatchDataset(
            [images[i] for i in split.train_unlabeled],
            cfg.semi.pseudo_dir.expanduser(),
            keep=cfg.semi.keep_confident,
            patch_size=cfg.train.patch_size,
            patches_per_image=cfg.train.patches_per_image,
            augment=True,
            seed=cfg.seed,
        )
        console.print(
            f"  + {len(split.train_unlabeled)} unlabeled images, "
            f"{unlabeled_dataset.mean_retained:.1%} of their pixels confident enough to use"
        )

    outcome = run_training(
        model,
        cfg,
        [images[i] for i in split.train_labeled],
        [images[i] for i in split.val],
        run_dir=run_dir,
        device=device,
        unlabeled=unlabeled_dataset,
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
    threshold = cfg.eval.threshold
    sweep: list[dict[str, float]] = []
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
def uncertainty(
    run: Annotated[str, typer.Argument()],
    members: Annotated[list[str] | None, typer.Option("--member")] = None,
    alpha: Annotated[float, typer.Option("--alpha")] = 0.05,
    samples: Annotated[int, typer.Option("--samples")] = 20,
    device: Annotated[str, typer.Option("--device")] = "cuda",
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Calibration, conformal abstention and the referral curve for a trained run.

    Pass one run to use MC Dropout (the run must have been trained with
    model.dropout > 0), or add --member run2 --member run3 to build a deep
    ensemble instead.

    Every fitted parameter -- temperature, conformal band -- comes from the
    validation split. The test images are predicted once, at the end, by code
    that can no longer change anything.
    """
    import json

    import torch

    from rvu.config import ExperimentConfig
    from rvu.models.factory import build_model
    from rvu.plots import pixel_referral_plot, referral_plot, reliability_diagram
    from rvu.seeding import seed_everything
    from rvu.uncertainty.report import build_report

    run_dir = _resolve_run(runs_dir, run)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = ExperimentConfig.model_validate(manifest["config"])
    seed_everything(cfg.seed)

    directories = [run_dir, *[_resolve_run(runs_dir, m) for m in (members or [])]]
    estimator = "mc-dropout" if len(directories) == 1 else "ensemble"
    if estimator == "mc-dropout" and cfg.model.dropout <= 0.0:
        console.print(
            "[red]this run was trained without dropout, so MC Dropout has nothing to "
            "sample. Train the mc-dropout arm, or pass --member for an ensemble.[/red]"
        )
        raise typer.Exit(code=1)

    loaded: list[torch.nn.Module] = []
    for directory in directories:
        state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        model = build_model(ExperimentConfig.model_validate(state["config"]).model)
        model.load_state_dict(state["model_state_dict"])
        loaded.append(model.to(device))

    images, split, test_ids = _partition(cfg)
    passes = samples if estimator == "mc-dropout" else len(loaded)
    console.print(
        f"[bold]{estimator}[/bold] over {len(loaded)} model(s), alpha={alpha}, "
        f"{passes} passes per image"
    )

    from rich.progress import BarColumn, Progress, TaskID, TextColumn, TimeElapsedColumn

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        tasks: dict[str, TaskID] = {}

        def on_progress(stage: str, done: int, total: int) -> None:
            if stage not in tasks:
                tasks[stage] = progress.add_task(stage, total=total)
            progress.update(tasks[stage], completed=done)

        report, figures = build_report(
            loaded,
            [images[i] for i in split.val],
            [images[i] for i in test_ids],
            estimator=estimator,
            device=device,
            tile=cfg.eval.tile,
            overlap=cfg.eval.overlap,
            threshold=manifest.get("extra", {}).get("threshold", cfg.eval.threshold),
            n_samples=samples,
            alpha=alpha,
            seed=cfg.seed,
            on_progress=on_progress,
        )

    reliability_diagram(
        figures["reliability"], run_dir / "calibration.png",
        title=f"Calibration — {cfg.name} ({estimator})",
    )
    referral_plot(
        figures["referral"], run_dir / "referral.png",
        title=f"Quality against automated coverage — {cfg.name}",
    )
    pixel_referral_plot(
        figures["pixel_referral"], run_dir / "pixel-referral.png",
        title=f"Quality against human review — {cfg.name}",
    )
    (run_dir / "uncertainty.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")

    s = report.summary
    console.print(f"  temperature            {report.temperature:.3f}")
    console.print(f"  ECE on val   before    {s['val_ece_before']:.4f}")
    console.print(f"               after     {s['val_ece_after']:.4f}")
    conf = s["conformal"]
    console.print(
        f"  conformal    target    {conf['target_coverage']:.3f}"
        f"  ->  measured {conf['empirical_coverage_mean']:.4f}"
    )
    console.print(
        f"               review    {conf['review_rate_mean']:.1%} of in-FOV pixels need a human"
    )
    console.print(
        f"                         ({conf['ambiguous_rate_mean']:.1%} ambiguous, "
        f"{conf['empty_set_rate_mean']:.1%} unsupported)"
    )
    console.print("  image-level referral — 12 images, so check against the null:")
    for name, sig in s["referral_significance"].items():
        z = (sig["observed"] - sig["null_mean"]) / sig["null_std"]
        verdict = (
            "[green]resolved[/green]" if abs(z) > 2
            else "[dim]indistinguishable from chance[/dim]"
        )
        console.print(
            f"    {name:<14} {sig['observed']:+7.1%}   null sd {sig['null_std']:.1%}"
            f"   z={z:+.2f}   {verdict}"
        )
    pix = s["pixel_referral"]
    console.print("  pixel-level referral — millions of decisions, so this one resolves:")
    for row in pix["curve"]:
        if row["review_fraction"] in (0.0, 0.01, 0.05, 0.10):
            boundary = row.get("dice_boundary")
            shown = f"   outline {boundary:.4f}" if boundary is not None else ""
            margin = (
                f"   margin {row['dice_guided'] - boundary:+.4f}"
                if boundary is not None else ""
            )
            console.print(
                f"    review {row['review_fraction']:>5.1%}   guided {row['dice_guided']:.4f}"
                f"{shown}   random {row['dice_random']:.4f}{margin}"
            )
    for target in ("0.90", "0.95"):
        share = pix[f"review_for_dice_{target}"]
        shown = f"{share:.1%} of each image" if share is not None else "not reachable within 20%"
        console.print(f"    Dice {target} needs   {shown}")
    console.print(f"[green]figures and uncertainty.json written to {run_dir}[/green]")


@app.command()
def compare(
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    metric: Annotated[str, typer.Option("--metric")] = "dice",
    against: Annotated[str | None, typer.Option("--against")] = None,
) -> None:
    """Table every finished run side by side, overall and per clinical group.

    Reported per group as well as overall, because healthy retinas beat
    pathological ones by 8.1 Dice points, 95% CI [6.1, 10.1] over five seeds. An
    aggregate number can improve while the pathological images -- the ones the
    task exists for -- do not move at all. For the gap itself with its interval,
    use `rvu group-gap`; these per-group columns are means without one.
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
    if against is None:
        console.print(
            "\n[dim]These are marginal intervals, and overlap between them is NOT a test "
            "of difference. Pass --against <arm> for the paired comparison.[/dim]"
        )
        return

    # Every arm is scored on the same test images, so the difference can be
    # bootstrapped per image. Pairing removes image difficulty from the
    # comparison and is far more sensitive than asking whether two marginal
    # intervals happen to overlap.
    import numpy as np

    from rvu.metrics.bootstrap import paired_bootstrap_diff

    by_name = {d["config"]["name"]: d for d in manifests}
    if against not in by_name:
        console.print(f"[red]no finished run named {against!r}[/red]")
        raise typer.Exit(code=1)

    def scores(data: dict[str, object]) -> np.ndarray:
        rows = data["metrics"]["test"]["per_image"]  # type: ignore[index]
        return np.array([row[metric] for row in sorted(rows, key=lambda r: r["image_id"])])

    reference = scores(by_name[against])
    paired = Table(title=f"paired difference in {metric} against '{against}'")
    for column in ("arm", "difference", "95% CI", "verdict"):
        paired.add_column(column, justify="left" if column in ("arm", "verdict") else "right")

    for name, data in by_name.items():
        if name == against:
            continue
        other = scores(data)
        if other.shape != reference.shape:
            continue
        mean, low, high = paired_bootstrap_diff(other, reference, seed=0)
        distinguishable = low > 0.0 or high < 0.0
        verdict = (
            "[green]differs[/green]" if distinguishable
            else "[dim]indistinguishable[/dim]"
        )
        paired.add_row(name, f"{mean:+.4f}", f"[{low:+.4f}, {high:+.4f}]", verdict)

    console.print()
    console.print(paired)
    console.print(
        "\n[dim]An interval containing zero means this data cannot separate the two arms. "
        "It does not mean they are equal.[/dim]"
    )


def _resolve_run(runs_dir: Path, spec: Path | str) -> Path:
    """Accept either a run directory or an arm name.

    Run directories are timestamped, so referring to them by shell glob is
    fragile: `runs/*seed-1*` matches the U-Net's seed 1 and also
    imagenet-seed-1, teacher12-seed-1 and ssl-pseudo-all-seed-1, and the command
    fails with a wall of paths. Naming the arm is unambiguous, and when an arm
    has several runs the most recent finished one is used.
    """
    candidate = Path(spec)
    if candidate.is_dir():
        return candidate

    found = _latest_run(runs_dir, str(spec))
    if found is not None:
        return found

    import json

    known = sorted(
        {
            json.loads(path.read_text())["config"]["name"]
            for path in runs_dir.glob("*/manifest.json")
        }
    )
    console.print(
        f"[red]no finished run named {str(spec)!r}, and no such directory[/red]\n"
        f"[dim]known arms: {', '.join(known)}[/dim]"
    )
    raise typer.Exit(code=1)


def _latest_run(runs_dir: Path, name: str) -> Path | None:
    """Most recent finished run with this config name, or None."""
    import json

    found: list[Path] = []
    for path in sorted(runs_dir.glob("*/manifest.json")):
        data = json.loads(path.read_text())
        if data["config"]["name"] == name and data.get("metrics", {}).get("test"):
            found.append(path.parent)
    return found[-1] if found else None


@app.command()
def phase3(
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
    skip_ensemble: Annotated[bool, typer.Option("--skip-ensemble")] = False,
) -> None:
    """Run the whole semi-supervised study in one command.

    Eleven training runs with the dependencies handled, because three of the
    steps cannot start until an earlier one has produced a model:

      1. ssl-control          12 labeled images, no unlabeled data. It is both
                              the control arm and the teacher, so the whole
                              study comes from one code state.
      2. pseudo-labels        generated from that model
      3. ssl-pseudo-*         three filter levels
      4. teacher12-seed-*     four more members on the SAME 12 images
      5. pseudo-labels        regenerated from the five-member ensemble
      6. ssl-ens-*            the same three filter levels, better teacher

    Finished arms are skipped, so interrupting and re-running resumes.
    """
    data_root = Path("~/data").expanduser()

    def run_queue(directory: Path) -> None:
        queue(directory=directory, runs_dir=runs_dir, device=device, skip_done=True)

    console.rule("[bold]1-3  single-teacher pseudo-labeling")
    if _latest_run(runs_dir, "ssl-control") is None:
        train(
            config=Path("configs/phase3/01-ssl-control.yaml"),
            runs_dir=runs_dir,
            device=device,
        )
    else:
        console.print("[dim]ssl-control already trained — reusing it[/dim]")
    pseudo_labels(
        teacher="ssl-control", out=data_root / "pseudo-12", device=device, runs_dir=runs_dir
    )
    run_queue(Path("configs/phase3"))

    if skip_ensemble:
        console.rule("[bold]done (ensemble skipped)")
        return

    console.rule("[bold]4-6  ensemble teacher")
    run_queue(Path("configs/seeds-12"))
    pseudo_labels(
        teacher="ssl-control",
        out=data_root / "pseudo-12-ens",
        device=device,
        members=[f"teacher12-seed-{i}" for i in (1, 2, 3, 4)],
        runs_dir=runs_dir,
    )
    run_queue(Path("configs/phase3-ens"))

    console.rule("[bold]phase 3 complete")
    compare(runs_dir=runs_dir, metric="dice", against="ssl-control")


@app.command()
def pseudo_labels(
    teacher: Annotated[str, typer.Argument()],
    out: Annotated[Path, typer.Option("--out")] = Path("data/pseudo"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
    members: Annotated[list[str] | None, typer.Option("--member")] = None,
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Generate pseudo-labels for the unlabeled split, from a trained teacher.

    Writes one compressed float16 probability map per image. Nothing is
    thresholded here: the confidence is the point, and discarding it at
    generation time is what forced the 2024 pipeline to reconstruct a quality
    signal from vessel density afterwards (findings S3-1 and S3-2).
    """
    import json

    import torch

    from rvu.config import ExperimentConfig
    from rvu.evaluation import predict_all
    from rvu.models.factory import build_model
    from rvu.seeding import seed_everything
    from rvu.semisupervised.pseudo import PseudoLabel, coverage, save

    teacher_dir = _resolve_run(runs_dir, teacher)
    manifest = json.loads((teacher_dir / "manifest.json").read_text())
    cfg = ExperimentConfig.model_validate(manifest["config"])
    seed_everything(cfg.seed)

    images, split, _ = _partition(cfg)
    unlabeled = list(split.train_unlabeled)
    if not unlabeled:
        console.print(
            "[red]this run has no unlabeled images — its config sets n_labeled to null, "
            "so every training image is already annotated[/red]"
        )
        raise typer.Exit(code=1)

    # Every teacher must have been trained on the same labeled subset. A member
    # trained on more images would carry the unlabeled images' real annotations
    # into the pseudo-labels -- a leak that inflates the result invisibly.
    teachers: list[torch.nn.Module] = []
    val_dices: list[float] = []
    for directory in [teacher_dir, *[_resolve_run(runs_dir, m) for m in (members or [])]]:
        state = torch.load(directory / "best.pt", map_location=device, weights_only=False)
        member_cfg = ExperimentConfig.model_validate(state["config"])
        if member_cfg.data.n_labeled != cfg.data.n_labeled:
            console.print(
                f"[red]{directory.name} was trained with n_labeled="
                f"{member_cfg.data.n_labeled}, the teacher with {cfg.data.n_labeled}. "
                "Mixing them would leak the unlabeled images' real labels.[/red]"
            )
            raise typer.Exit(code=1)
        model = build_model(member_cfg.model)
        model.load_state_dict(state["model_state_dict"])
        teachers.append(model.to(device).eval())
        val_dices.append(float(state["val_dice"]))

    label = "ensemble" if len(teachers) > 1 else "single model"
    console.print(
        f"teacher [bold]{cfg.name}[/bold] ({label} of {len(teachers)}, "
        f"val Dice {sum(val_dices) / len(val_dices):.4f}) -> {len(unlabeled)} unlabeled images"
    )

    items = [images[i] for i in unlabeled]
    per_member = [
        predict_all(m, items, device=device, tile=cfg.eval.tile, overlap=cfg.eval.overlap)
        for m in teachers
    ]
    predictions = per_member[0]
    if len(per_member) > 1:
        import numpy as np

        for index, prediction in enumerate(predictions):
            prediction.prob[...] = np.mean(
                [member[index].prob for member in per_member], axis=0
            )

    out.mkdir(parents=True, exist_ok=True)
    table = Table(title=f"pseudo-labels -> {out}")
    table.add_column("image")
    table.add_column("confident pixels", justify="right")
    kept = []
    for prediction in predictions:
        share = coverage(prediction.prob, prediction.fov)
        kept.append(share)
        save(
            PseudoLabel(prediction.item.image_id, prediction.prob, prediction.fov), out
        )
        table.add_row(prediction.item.image_id, f"{share:.1%}")
    console.print(table)
    console.print(
        f"  mean retained {sum(kept) / len(kept):.1%} of in-FOV pixels — this is how much "
        "supervision the unlabeled pool actually supplies"
    )
    (out / "source.json").write_text(
        json.dumps(
            {
                "teacher_runs": [teacher_dir.name, *[str(m) for m in (members or [])]],
                "teacher_commit": manifest["git"]["commit"],
                "teacher_val_dice_mean": sum(val_dices) / len(val_dices),
                "teacher_n_labeled": cfg.data.n_labeled,
                "images": unlabeled,
                "mean_retained": sum(kept) / len(kept),
            },
            indent=2,
        )
        + "\n"
    )


@app.command()
def seeds(
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    metric: Annotated[str, typer.Option("--metric")] = "dice",
    against: Annotated[str | None, typer.Option("--against")] = None,
) -> None:
    """Compare arms across their seed replicates.

    This is the comparison that holds training randomness accountable. The paired
    bootstrap in `compare --against` answers "did these two trained models differ
    on these test images"; this answers "does one arm beat the other", which is a
    different and usually more interesting question -- and the one where a single
    unlucky run once made ImageNet look significant.
    """
    import json

    from rvu.seed_analysis import compare_seed_groups, group_runs

    manifests = []
    for path in sorted(runs_dir.glob("*/manifest.json")):
        data = json.loads(path.read_text())
        if data.get("metrics", {}).get("test"):
            manifests.append(data)
    if not manifests:
        console.print("[red]no finished runs found[/red]")
        raise typer.Exit(code=1)

    groups = group_runs(manifests, metric=metric)
    replicated = {k: g for k, g in groups.items() if len(g.scores) >= 2}

    table = Table(title=f"{metric} across seed replicates")
    for column in ("arm", "n", "mean", "sd", "range"):
        table.add_column(column, justify="left" if column == "arm" else "right")
    for name in sorted(groups):
        group = groups[name]
        table.add_row(
            group.name,
            str(len(group.scores)),
            f"{group.mean:.4f}",
            f"{group.sd:.4f}" if len(group.scores) > 1 else "—",
            f"[{min(group.scores):.4f}, {max(group.scores):.4f}]"
            if len(group.scores) > 1
            else "—",
        )
    console.print(table)

    if against is None:
        console.print(
            "\n[dim]Pass --against <arm> for exact permutation tests. Arms with a single "
            "run show no spread: one run cannot be compared with a distribution.[/dim]"
        )
        return

    if against not in replicated:
        console.print(
            f"[red]{against!r} has fewer than two seed replicates — nothing to "
            "compare against[/red]"
        )
        raise typer.Exit(code=1)

    reference = replicated[against]
    comparison = Table(title=f"exact permutation test against '{against}'")
    for column in ("arm", "n", "difference", "p", "verdict"):
        comparison.add_column(column, justify="left" if column in ("arm", "verdict") else "right")
    for name in sorted(replicated):
        if name == against:
            continue
        result = compare_seed_groups(replicated[name], reference)
        verdict = (
            "[green]differs[/green]" if result.p_value < 0.05
            else "[dim]indistinguishable[/dim]"
        )
        comparison.add_row(
            name,
            str(len(replicated[name].scores)),
            f"{result.difference:+.4f}",
            f"{result.p_value:.3f}",
            verdict,
        )
    console.print()
    console.print(comparison)
    console.print(
        "\n[dim]Accounts for training variation, which the paired bootstrap holds "
        "fixed at one draw.[/dim]"
    )


@app.command()
def diagnose(
    config: ConfigPath,
    scope: Annotated[str, typer.Option("--scope")] = "test",
) -> None:
    """Checks that can invalidate this study's conclusions, and need no model.

    Two questions the results cannot answer about themselves:

    1. How much Dice does a one-pixel annotation ambiguity move? Every arm here
       sits within one point of every other, and published inter-observer
       agreement on retinal vessels is about 0.80. If a one-pixel perturbation
       of the ground truth costs more than the gap between two arms, that gap
       measures agreement with one annotator's hand.
    2. Do the clinical groups differ in how much vessel they contain? Dice and
       AUC-PR are both prevalence-dependent, so the second cannot corroborate
       the first against a prevalence explanation -- which is what this project
       claimed it did.
    """
    from rvu.diagnostics import annotation_noise, cl_dice_noise, summarize, vessel_prevalence

    cfg = load_config(config)
    images, split, test_ids = _partition(cfg)
    chosen = {
        "test": test_ids,
        "train": split.train_labeled,
        "all": tuple(sorted(images)),
    }[scope]
    items = [images[i] for i in chosen]
    console.print(f"[bold]{scope}[/bold] — {len(items)} images\n")

    noise = annotation_noise(items)
    table = Table(title="annotation-noise floor — Dice(GT, one-pixel perturbation of GT)")
    for column in ("perturbation", "mean", "sd", "min", "max"):
        table.add_column(column, justify="left" if column == "perturbation" else "right")
    for label, values in (
        ("grown by 1px", [n.dilated for n in noise]),
        ("shrunk by 1px", [n.eroded for n in noise]),
        ("shifted 1px diagonally", [n.jittered for n in noise]),
    ):
        stats = summarize(values)
        table.add_row(
            label, f"{stats['mean']:.4f}", f"{stats['sd']:.4f}",
            f"{stats['min']:.4f}", f"{stats['max']:.4f}",
        )
    cl_stats = summarize(cl_dice_noise(items))
    table.add_row(
        "shrunk by 1px (clDice)", f"{cl_stats['mean']:.4f}", f"{cl_stats['sd']:.4f}",
        f"{cl_stats['min']:.4f}", f"{cl_stats['max']:.4f}",
    )
    console.print(table)
    worst = 1.0 - min(summarize([n.dilated for n in noise])["mean"],
                      summarize([n.eroded for n in noise])["mean"])
    console.print(
        f"  [bold]one pixel of annotation ambiguity is worth ~{worst:.4f} Dice[/bold] — "
        "any arm-to-arm gap smaller than this is not interpretable\n"
    )

    prevalence = vessel_prevalence(items)
    groups = sorted({p.group for p in prevalence})
    table = Table(title="vessel prevalence by clinical group")
    for column in ("group", "n", "vessel %", "sd", "skeleton %"):
        table.add_column(column, justify="left" if column == "group" else "right")
    for group in groups:
        rows = [p for p in prevalence if p.group == group]
        v = summarize([p.vessel_fraction for p in rows])
        s = summarize([p.skeleton_fraction for p in rows])
        table.add_row(
            group, str(len(rows)), f"{v['mean']:.2%}", f"{v['sd']:.2%}", f"{s['mean']:.3%}"
        )
    console.print(table)
    console.print(
        "  [dim]If the healthy group carries more vessel than the pathological ones, "
        "the 8-point Dice gap may be prevalence rather than difficulty.[/dim]"
    )


@app.command()
def filter_diagnosis(
    run: Annotated[str, typer.Argument()],
    keeps: Annotated[str, typer.Option("--keeps")] = "0.9,0.7,0.5",
    device: Annotated[str, typer.Option("--device")] = "cuda",
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """What does a confidence filter on pseudo-labels actually discard?

    Filtering pseudo-labels by confidence destroyed their benefit in this study,
    and three independent lines of work report the same effect with a named
    mechanism: uncertain pixels are the boundaries and the thin branches, so
    discarding them removes the only structure a student has left to learn.

    This measures that on this data instead of quoting it. If the discarded set
    is disproportionately vessel centreline and vessel edge, the explanation is
    demonstrated rather than borrowed.
    """
    import json

    import torch

    from rvu.config import ExperimentConfig
    from rvu.diagnostics import filter_composition
    from rvu.evaluation import predict_all
    from rvu.models.factory import build_model
    from rvu.seeding import seed_everything

    run_dir = _resolve_run(runs_dir, run)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    cfg = ExperimentConfig.model_validate(manifest["config"])
    seed_everything(cfg.seed, deterministic=cfg.train.deterministic)
    images, split, _ = _partition(cfg)

    unlabeled = list(split.train_unlabeled)
    if not unlabeled:
        console.print("[red]this run has no unlabeled images[/red]")
        raise typer.Exit(code=1)

    state = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model = build_model(ExperimentConfig.model_validate(state["config"]).model)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    predictions = predict_all(
        model, [images[i] for i in unlabeled], device=device,
        tile=cfg.eval.tile, overlap=cfg.eval.overlap,
    )

    table = Table(title=f"what the confidence filter discards — teacher '{cfg.name}'")
    for column in (
        "keep", "vessel % of kept", "vessel % of discarded", "vessel kept",
        "centreline kept", "vessel edge discarded",
    ):
        table.add_column(column, justify="right" if column != "keep" else "left")

    for keep in [float(k) for k in keeps.split(",")]:
        rows = [
            filter_composition(p.prob, p.truth, p.fov, keep=keep) for p in predictions
        ]
        table.add_row(
            f"{keep:.0%}",
            f"{np.mean([r.vessel_share_kept for r in rows]):.2%}",
            f"{np.mean([r.vessel_share_discarded for r in rows]):.2%}",
            f"{np.mean([r.vessel_recall_kept for r in rows]):.1%}",
            f"{np.mean([r.skeleton_recall_kept for r in rows]):.1%}",
            f"{np.mean([r.boundary_share_discarded for r in rows]):.2%}",
        )
    console.print(table)
    console.print(
        "\n[dim]If the discarded set is far richer in vessel than the kept set, the "
        "filter is removing exactly the structure the student needed.[/dim]"
    )


@app.command()
def robustness(
    arms: Annotated[list[str], typer.Argument()],
    device: Annotated[str, typer.Option("--device")] = "cuda",
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Does the ranking of these arms survive a one-pixel change in the annotation?

    On this data a one-pixel move of the ground-truth boundary is worth about
    0.12 Dice, while the entire spread between arms is 0.010 -- a factor of
    twelve. That alone does not invalidate the comparisons: every arm is scored
    against the same target, so a systematic bias in the target largely cancels.

    What it does mean is that the ranking must be demonstrated to survive an
    equally defensible annotation rather than assumed to. This re-scores each arm
    against the truth grown and shrunk by one pixel and reports whether the order
    changes. If it does, no comparison in this study is reportable.
    """
    import json

    import torch

    from rvu.config import ExperimentConfig
    from rvu.diagnostics import perturbed_truth
    from rvu.evaluation import predict_all
    from rvu.metrics.segmentation import dice
    from rvu.models.factory import build_model
    from rvu.seeding import seed_everything

    modes = ("as-is", "grown", "shrunk")
    results: dict[str, dict[str, float]] = {}

    for arm in arms:
        run = _resolve_run(runs_dir, arm)
        manifest = json.loads((run / "manifest.json").read_text())
        cfg = ExperimentConfig.model_validate(manifest["config"])
        seed_everything(cfg.seed, deterministic=cfg.train.deterministic)
        images, _, test_ids = _partition(cfg)

        state = torch.load(run / "best.pt", map_location=device, weights_only=False)
        model = build_model(ExperimentConfig.model_validate(state["config"]).model)
        model.load_state_dict(state["model_state_dict"])
        model.to(device).eval()

        threshold = manifest.get("extra", {}).get("threshold", cfg.eval.threshold)
        predictions = predict_all(
            model, [images[i] for i in test_ids], device=device,
            tile=cfg.eval.tile, overlap=cfg.eval.overlap,
        )
        results[cfg.name] = {
            mode: float(
                np.mean([
                    dice(
                        (p.prob >= threshold) & p.fov,
                        perturbed_truth(p.truth, p.fov, mode),
                    )
                    for p in predictions
                ])
            )
            for mode in modes
        }
        console.print(f"[dim]scored {cfg.name}[/dim]")

    table = Table(title="mean Dice under three equally defensible annotations")
    table.add_column("arm")
    for mode in modes:
        table.add_column(mode, justify="right")
    table.add_column("rank (as-is → grown → shrunk)", justify="right")

    order = {
        mode: [n for n, _ in sorted(results.items(), key=lambda kv: -kv[1][mode])]
        for mode in modes
    }
    for name in order["as-is"]:
        ranks = " → ".join(str(order[m].index(name) + 1) for m in modes)
        table.add_row(name, *[f"{results[name][m]:.4f}" for m in modes], ranks)
    console.print(table)

    stable = all(order[m] == order["as-is"] for m in modes)
    if stable:
        console.print(
            "\n[green]The ranking is unchanged under both perturbations.[/green] "
            "The comparisons survive annotation ambiguity, even though the absolute "
            "numbers do not."
        )
    else:
        console.print(
            "\n[red]The ranking changes.[/red] An equally defensible annotation "
            "reorders these arms, so the differences between them are not reportable "
            "as differences in segmentation quality."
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


@app.command("group-gap")
def group_gap_command(
    arm: Annotated[str, typer.Argument()],
    metric: Annotated[str, typer.Option("--metric")] = "dice",
    reference: Annotated[str, typer.Option("--reference")] = "h",
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Is the healthy-versus-pathological gap larger than this data can explain?

    The gap has been quoted throughout this project as a headline result, and
    until now it was one seed and a bare difference of means. Three other
    single-seed readings in this study did not survive replication, so this one
    is reported with both sources of noise it is exposed to: four images per
    group, and five initialisations.
    """
    import json

    from rvu.analysis import group_gap
    from rvu.seed_analysis import group_key

    per_seed = []
    for path in sorted(runs_dir.glob("*/manifest.json")):
        data = json.loads(path.read_text())
        if not data.get("metrics", {}).get("test"):
            continue
        if group_key(data["config"]["name"]) != arm:
            continue
        per_seed.append(data["metrics"]["test"]["per_image"])
    if not per_seed:
        console.print(f"[red]no finished runs in arm {arm!r}[/red]")
        raise typer.Exit(code=1)

    result = group_gap(per_seed, metric=metric, reference=reference)

    table = Table(title=f"{metric} by clinical group — arm '{arm}', {result.n_seeds} seeds")
    for column in ("group", "mean", "95% CI"):
        table.add_column(column, justify="left" if column == "group" else "right")
    for name in sorted(result.means):
        low, high = result.intervals[name]
        table.add_row(name, f"{result.means[name]:.4f}", f"[{low:.4f}, {high:.4f}]")
    console.print(table)

    spread = (
        f"{min(result.per_seed_gaps):+.4f} to {max(result.per_seed_gaps):+.4f}"
        if result.n_seeds > 1
        else "single seed"
    )
    verdict = (
        "[green]interval excludes zero[/green]"
        if result.resolved
        else "[yellow]interval contains zero — unresolved on this data[/yellow]"
    )
    console.print(
        f"\n{reference} minus the rest: [bold]{result.gap:+.4f}[/bold] "
        f"[{result.gap_ci[0]:+.4f}, {result.gap_ci[1]:+.4f}]  {verdict}"
        f"\nacross seeds the gap ranges {spread}"
        f"\nexact permutation test: p = {result.p_value:.4f} "
        f"over {result.n_permutations} arrangements"
    )
    console.print(
        "\n[dim]The permutation test asks whether the LABELS carry information; the "
        "interval asks how precisely the size of the gap is known. They can disagree, "
        "and if they do, both go in the report.[/dim]"
    )


def _phase4_splits(
    cfg: ExperimentConfig,
) -> tuple[dict[str, HRFImage], dict[str, list[str]]]:
    """The split every Phase 4 arm is held to, as plain id lists."""
    images, split, test_ids = _partition(cfg)
    return images, {
        "train_labeled": list(split.train_labeled),
        "train_unlabeled": list(split.train_unlabeled),
        "val": list(split.val),
        "test": list(test_ids),
    }


@app.command("nnunet-export")
def nnunet_export(
    config: ConfigPath,
    work: Annotated[Path, typer.Option("--work")] = Path("~/nnunet"),
    trainer: Annotated[str, typer.Option("--trainer")] = "nnUNetTrainer_250epochs",
    fold: Annotated[int, typer.Option("--fold")] = 0,
    gpu_memory_target: Annotated[float, typer.Option("--gpu-memory-target")] = 6.0,
    workers: Annotated[
        int, typer.Option("--nnunet-workers", help="0 = single-threaded, safest under WSL2")
    ] = 0,
) -> None:
    """Write the HRF dataset in nnU-Net's raw format, on this project's splits.

    nnU-Net gets exactly the 27 images our supervised arms train on. The 6
    validation and 12 test images go into imagesTs so it predicts them, and it
    is never given their labels -- the exporter refuses if the two sets overlap
    rather than trusting the caller.
    """
    from rvu.external import nnunet

    cfg = load_config(config)
    images, splits = _phase4_splits(cfg)
    work_root = work.expanduser()

    predict_ids = splits["val"] + splits["test"]
    root = nnunet.export(
        images,
        train_ids=splits["train_labeled"],
        predict_ids=predict_ids,
        raw_root=work_root / "raw",
    )

    script = work_root / "run_nnunet.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("\n".join(["#!/usr/bin/env bash", *nnunet.commands(
        work_root,
        trainer=trainer,
        fold=fold,
        gpu_memory_target=gpu_memory_target,
        workers=workers,
    )]) + "\n")
    script.chmod(0o755)

    console.print(
        f"[green]{len(splits['train_labeled'])} training and {len(predict_ids)} "
        f"held-out images written to {root}[/green]\n"
        f"run: [bold]{script}[/bold]"
    )


@app.command("nnunet-score")
def nnunet_score(
    config: ConfigPath,
    work: Annotated[Path, typer.Option("--work")] = Path("~/nnunet"),
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Score nnU-Net's predictions with this project's metric code.

    The threshold is swept on our 6 validation images and applied to the 12 test
    images, exactly as for every arm we trained ourselves. nnU-Net's own
    argmax output is ignored in favour of its probabilities, so both sides of the
    comparison are making the same kind of decision.
    """
    from rvu.external import nnunet
    from rvu.external.scoring import record_external_run

    cfg = load_config(config)
    images, splits = _phase4_splits(cfg)
    predictions_dir = work.expanduser() / "predictions"

    val_probs = nnunet.read_probabilities(predictions_dir, splits["val"])
    test_probs = nnunet.read_probabilities(predictions_dir, splits["test"])

    run_dir, threshold = record_external_run(
        cfg,
        test_items=[images[i] for i in splits["test"]],
        test_probs=test_probs,
        val_items=[images[i] for i in splits["val"]],
        val_probs=val_probs,
        splits=splits,
        runs_dir=runs_dir,
        extra={"predictions_dir": str(predictions_dir)},
    )
    import json

    manifest = json.loads((run_dir / "manifest.json").read_text())
    console.print(f"[green]{cfg.name} -> {run_dir}[/green] (threshold {threshold:.2f})")
    console.print(manifest["metrics"]["test"]["summary"])


@app.command("sam2")
def sam2_zeroshot(
    config: ConfigPath,
    weights: Annotated[str, typer.Option("--weights")] = "sam2_b.pt",
    imgsz: Annotated[int, typer.Option("--imgsz")] = 1024,
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Ask a promptable foundation model for vessels, and bound the answer.

    Reports three numbers per image: the best single region SAM 2 proposes, the
    best subset of its proposals chosen with the ground truth in hand, and what
    the ground truth itself scores after the same downsample-and-upsample round
    trip. The second is an upper bound no prompt can beat; the third says how
    much of the shortfall is only resolution.
    """
    import numpy as np

    from rvu.external.sam2 import evaluate_image
    from rvu.external.scoring import record_external_run

    cfg = load_config(config)
    images, splits = _phase4_splits(cfg)

    results = []
    probs: dict[str, np.ndarray] = {}
    for image_id in splits["test"]:
        console.print(f"[dim]SAM 2: {image_id}[/dim]")
        result, mask = evaluate_image(images[image_id], weights=weights, imgsz=imgsz)
        results.append(result)
        probs[image_id] = mask

    table = Table(title=f"SAM 2 zero-shot — {len(results)} test images")
    for column in ("image", "proposals", "best single", "oracle subset", "resolution ceiling"):
        table.add_column(column, justify="left" if column == "image" else "right")
    for result in results:
        table.add_row(
            result.image_id,
            str(result.n_proposals),
            f"{result.best_single:.4f}",
            f"{result.oracle_union:.4f}",
            f"{result.resolution_ceiling:.4f}",
        )
    table.add_row(
        "[bold]mean",
        f"{np.mean([r.n_proposals for r in results]):.0f}",
        f"{np.mean([r.best_single for r in results]):.4f}",
        f"{np.mean([r.oracle_union for r in results]):.4f}",
        f"{np.mean([r.resolution_ceiling for r in results]):.4f}",
    )
    console.print(table)

    run_dir, _ = record_external_run(
        cfg,
        test_items=[images[i] for i in splits["test"]],
        test_probs=probs,
        splits=splits,
        runs_dir=runs_dir,
        extra={
            "weights": weights,
            "imgsz": imgsz,
            "zero_shot": [vars(r) for r in results],
        },
    )
    console.print(f"[green]{cfg.name} -> {run_dir}[/green]")
    console.print(
        "\n[dim]The scored arm is the ORACLE mask, not something SAM 2 could produce "
        "unprompted. It is an upper bound being reported as if it were a result, "
        "deliberately: if even the bound is low, no prompt would have helped.[/dim]"
    )


def _preflight(config_dir: Path, work: Path, device: str) -> list[tuple[str, str, str]]:
    """Prove each Phase 4 arm can start, before a night is spent finding out it cannot.

    Three of these arms depend on packages, downloaded weights and VRAM that
    nothing else in this project needs. A missing one costs nothing at 22:00 and
    costs the whole night at 03:00, so each check does the smallest thing that
    would actually fail: import the package, build the model, run one forward and
    backward pass at the real tile size, ask SAM 2 for proposals on one image.
    """
    import importlib.util
    import shutil
    import traceback

    checks: list[tuple[str, str, str]] = []

    def record(name: str, fn: Callable[[], str]) -> None:
        try:
            checks.append((name, "ok", fn()))
        except Exception as error:  # a preflight reports, it never raises
            detail = traceback.format_exc().strip().splitlines()[-1]
            checks.append((name, "FAILED", f"{type(error).__name__}: {detail[:90]}"))

    def sam_packages() -> str:
        missing = [
            m for m in ("transformers", "peft", "ultralytics")
            if importlib.util.find_spec(m) is None
        ]
        if missing:
            raise RuntimeError(f"missing {missing} — run: uv sync --extra torch --extra sam")
        return "transformers, peft, ultralytics importable"

    def nnunet_binary() -> str:
        for binary in ("nnUNetv2_plan_and_preprocess", "nnUNetv2_train", "nnUNetv2_predict"):
            if shutil.which(binary) is None:
                raise RuntimeError(f"{binary} not on PATH — run: uv sync --extra nnunet")
        return "nnUNetv2 commands on PATH"

    def medsam_step() -> str:
        import torch

        from rvu.losses import MaskedDiceBCELoss
        from rvu.models.factory import build_model

        cfg = load_config(config_dir / "02-medsam-lora.yaml")
        model = build_model(cfg.model).to(device)
        model.train()
        size = cfg.train.patch_size
        x = torch.randn(1, 3, size, size, device=device)
        y = torch.zeros(1, 1, size, size, device=device)
        mask = torch.ones_like(y)
        loss = MaskedDiceBCELoss(dice_weight=cfg.train.dice_weight)(model(x), y, mask)
        loss.backward()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
        del model, x, y, mask, loss
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return f"one step at {size}px, {trainable / 1e6:.1f} M trainable, peak {peak:.1f} GiB"

    def sam2_one_image() -> str:
        from rvu.external.sam2 import evaluate_image

        cfg = load_config(config_dir / "01-sam2.yaml")
        images, splits = _phase4_splits(cfg)
        result, _ = evaluate_image(images[splits["test"][0]], weights="sam2_b.pt", imgsz=1024)
        return f"{result.n_proposals} proposals on {result.image_id}"

    def export_ok() -> str:
        nnunet_export(config=config_dir / "03-nnunet.yaml", work=work)
        return f"raw dataset written under {work.expanduser()}"

    record("packages: sam", sam_packages)
    record("packages: nnunet", nnunet_binary)
    record("medsam: one training step", medsam_step)
    record("sam2: one image", sam2_one_image)
    record("nnunet: export", export_ok)
    return checks


@app.command()
def phase4(
    config_dir: Annotated[Path, typer.Option("--configs")] = Path("configs/phase4"),
    work: Annotated[Path, typer.Option("--work")] = Path("~/nnunet"),
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
    device: Annotated[str, typer.Option("--device")] = "cuda",
    trainer: Annotated[str, typer.Option("--trainer")] = "nnUNetTrainer_250epochs",
    fold: Annotated[int, typer.Option("--fold")] = 0,
    smoke: Annotated[bool, typer.Option("--smoke")] = False,
    skip: Annotated[str, typer.Option("--skip", help="comma-separated arm names")] = "",
    gpu_memory_target: Annotated[float, typer.Option("--gpu-memory-target")] = 6.0,
    workers: Annotated[
        int, typer.Option("--nnunet-workers", help="0 = single-threaded, safest under WSL2")
    ] = 0,
    skip_done: Annotated[bool, typer.Option("--skip-done/--rerun")] = True,
) -> None:
    """Every Phase 4 arm in one command, cheapest first, continuing past failures.

    Ordered by cost rather than by interest: SAM 2 finishes in minutes, MedSAM in
    a couple of hours, nnU-Net takes whatever is left. If the last one does not
    finish overnight, nothing earlier is lost -- and each arm writes its own run
    directory the moment it finishes, so a crash at 4 a.m. still leaves results.

    Run `--smoke` first. It takes a few minutes and fails now rather than at 3
    a.m. on a missing package, a checkpoint that will not download, or a ViT that
    does not fit in 8 GB.
    """
    import subprocess
    import traceback

    if smoke:
        console.rule("[bold]preflight")
        checks = _preflight(config_dir, work, device)
        table = Table()
        for column in ("check", "", "detail"):
            table.add_column(column)
        for name, status, detail in checks:
            colour = "green" if status == "ok" else "red"
            table.add_row(name, f"[{colour}]{status}[/{colour}]", detail)
        console.print(table)
        failed = [name for name, status, _ in checks if status != "ok"]
        if failed:
            console.print(f"\n[red]not ready: {', '.join(failed)}[/red]")
            raise typer.Exit(code=1)
        console.print(
            "\n[green]all three arms can start — now run `rvu phase4`[/green]"
        )
        return

    work_root = work.expanduser()
    outcomes: list[tuple[str, str]] = []

    skipped = {s.strip() for s in skip.split(",") if s.strip()}
    if skip_done:
        import json

        for path in runs_dir.glob("*/manifest.json"):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("metrics", {}).get("test"):
                # An arm that already produced test metrics is finished. Without
                # this, resuming after a crash in the last arm retrains the two
                # that succeeded -- which is how a night gets spent twice.
                skipped.add(str(data["config"]["name"]).split("-seed-")[0])

    def step(name: str, fn: Callable[[], None]) -> None:
        if any(token in name for token in skipped):
            console.print(f"[dim]skipping {name}[/dim]")
            outcomes.append((name, "skipped"))
            return
        console.rule(f"[bold]{name}")
        try:
            fn()
            outcomes.append((name, "ok"))
        except Exception:
            console.print(f"[red]{name} failed[/red]")
            console.print(traceback.format_exc())
            outcomes.append((name, "FAILED"))

    step("sam2-zeroshot", lambda: sam2_zeroshot(
        config=config_dir / "01-sam2.yaml", runs_dir=runs_dir
    ))
    step("medsam-lora", lambda: train(
        config=config_dir / "02-medsam-lora.yaml", runs_dir=runs_dir, device=device
    ))

    def run_nnunet() -> None:
        nnunet_export(
            config=config_dir / "03-nnunet.yaml",
            work=work,
            trainer=trainer,
            fold=fold,
            gpu_memory_target=gpu_memory_target,
            workers=workers,
        )
        subprocess.run(["bash", str(work_root / "run_nnunet.sh")], check=True)
        nnunet_score(config=config_dir / "03-nnunet.yaml", work=work, runs_dir=runs_dir)

    step("nnunet-2d", run_nnunet)

    console.rule("[bold]phase 4 finished")
    table = Table()
    table.add_column("arm")
    table.add_column("outcome")
    for name, outcome in outcomes:
        colour = {"ok": "green", "FAILED": "red"}.get(outcome, "dim")
        table.add_row(name, f"[{colour}]{outcome}[/{colour}]")
    console.print(table)
    console.print("\n[dim]then: uv run rvu compare --against supervised-unet[/dim]")


@app.command("sam2-probe")
def sam2_probe(
    config: ConfigPath = Path("configs/phase4/01-sam2.yaml"),
    weights: Annotated[str, typer.Option("--weights")] = "sam2_b.pt",
) -> None:
    """Find out how to make SAM 2 propose more than one region, and print the evidence.

    The preflight returned a single proposal for a whole fundus image, and the
    obvious knobs -- point-grid density, crops -- were rejected outright by the
    wrapper. An oracle bound over one proposal measures the call, not the model,
    so nothing built on this arm is reportable until the count moves.

    This prints raw facts rather than a verdict: the library version, the
    signature of the generator that is supposed to be running, and what each way
    of asking actually returns, including the full error when it does not work.
    """
    import inspect
    import traceback

    from rvu.external.sam2 import evaluate_image

    cfg = load_config(config)
    images, splits = _phase4_splits(cfg)
    item = images[splits["test"][0]]

    try:
        import ultralytics
        from ultralytics.models.sam.predict import Predictor

        console.print(f"ultralytics [bold]{ultralytics.__version__}[/bold]")
        console.print(f"Predictor.generate{inspect.signature(Predictor.generate)}")
    except Exception:
        console.print("[red]could not introspect the ultralytics SAM predictor[/red]")
        console.print(traceback.format_exc())

    attempts: list[tuple[str, dict[str, object]]] = [
        ("defaults", {}),
        ("points_stride=64", {"points_stride": 64}),
        ("crop_n_layers=1", {"crop_n_layers": 1}),
        ("conf=0.01", {"conf": 0.01}),
        ("conf=0.01, iou=0.5", {"conf": 0.01, "iou": 0.5}),
        ("max_det=1000", {"max_det": 1000}),
    ]

    table = Table(title=f"SAM 2 on {item.image_id}")
    for column in ("call", "returned", "in FOV", "oracle Dice", "error"):
        table.add_column(column, justify="left" if column in ("call", "error") else "right")

    for label, kwargs in attempts:
        try:
            result, _ = evaluate_image(
                item, weights=weights, imgsz=cfg.eval.tile * 2, generate_args=kwargs
            )
        except Exception as error:  # a probe reports, it never raises
            table.add_row(label, "-", "-", "-", f"[red]{type(error).__name__}: {error}[/red]"[:120])
            continue
        table.add_row(
            label, str(result.n_raw), str(result.n_proposals),
            f"{result.oracle_union:.4f}", "",
        )
    console.print(table)
    console.print(
        "\n[dim]Dozens or hundreds of proposals means segment-everything ran. A count "
        "of one means it did not, and the SAM 2 arm stays unreported until it does.[/dim]"
    )
