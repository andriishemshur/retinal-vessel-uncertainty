"""Command line entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from rvu.config import load_config
from rvu.data.hrf import discover, groups_of
from rvu.data.splits import assert_disjoint, holdout_test, split_images_stratified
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


@app.command()
def manifest(
    config: ConfigPath,
    runs_dir: Annotated[Path, typer.Option("--runs-dir")] = Path("runs"),
) -> None:
    """Write a run manifest for this config without training. Useful for a dry run."""
    cfg = load_config(config)
    groups = groups_of(discover(cfg.data.root))
    dev_ids, test_ids = holdout_test(
        groups, test_fraction=cfg.data.test_fraction, seed=cfg.data.split_seed
    )
    split = split_images_stratified(
        {i: groups[i] for i in dev_ids},
        val_fraction=cfg.data.val_fraction,
        n_labeled=cfg.data.n_labeled,
        seed=cfg.data.split_seed,
    )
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
