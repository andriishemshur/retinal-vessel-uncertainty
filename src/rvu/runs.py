"""Run manifests.

Every run writes `runs/<run-id>/manifest.json` recording the commit it ran from,
the complete config, the seed, and the exact image ids in each split. A result
that cannot be traced back to a commit does not go into the write-up.

Recording the split ids rather than just the seed is deliberate: it means a
manifest stays readable even if the splitting code later changes.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rvu.config import ExperimentConfig


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool

    def describe(self) -> str:
        return f"{self.commit}{'-dirty' if self.dirty else ''}"


def git_state() -> GitState:
    """The commit this run started from, and whether the tree was modified.

    A dirty tree is recorded, not refused: refusing would push people to commit
    junk just to launch a run. But a result from a dirty tree is not reportable,
    and the manifest says so plainly.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return GitState(commit="unknown", dirty=True)
    return GitState(commit=commit, dirty=bool(status))


def new_run_id(name: str) -> str:
    """A sortable, unique-enough identifier: `20260901-141230-baseline`."""
    return f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{name}"


def write_manifest(
    run_dir: Path,
    *,
    config: ExperimentConfig,
    splits: dict[str, tuple[str, ...]],
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write `manifest.json` and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    state = git_state()
    manifest: dict[str, Any] = {
        "run_id": run_dir.name,
        "written_at": datetime.now(UTC).isoformat(),
        "git": {"commit": state.commit, "dirty": state.dirty},
        "reportable": not state.dirty,
        "config": json.loads(config.model_dump_json()),
        "splits": {key: list(value) for key, value in splits.items()},
        "metrics": metrics or {},
    }
    if extra:
        manifest["extra"] = extra

    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path
