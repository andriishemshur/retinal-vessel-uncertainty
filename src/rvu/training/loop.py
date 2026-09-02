"""The training loop.

Two things here are direct responses to the 2024 audit:

- `model.train()` is called at the top of every epoch, and an assertion checks
  it before each optimiser step. Finding S1-2 was that the 2024 semi-supervised
  run called `model.train()` once *outside* the loop and `model.eval()` inside
  it, so 49 of its 50 epochs trained with BatchNorm frozen. That is a silent
  failure -- the loss still goes down -- so it gets a runtime guard rather than
  a comment.
- Model selection uses whole-image Dice on the validation set, not patch loss.
  Finding S2-2 was that the 2024 validation set was re-cropped at random every
  epoch, so "best validation loss" partly selected a lucky draw of crops. Here
  validation is deterministic and measures the quantity actually being reported.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from rvu.config import ExperimentConfig
from rvu.data.hrf import HRFImage
from rvu.data.patches import PatchDataset
from rvu.evaluation import evaluate
from rvu.losses import MaskedDiceBCELoss
from rvu.seeding import worker_init_fn
from rvu.semisupervised.pseudo import ramp_up


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_dice: float | None
    seconds: float = 0.0
    val_seconds: float = 0.0


@dataclass
class TrainOutcome:
    history: list[EpochRecord]
    best_epoch: int
    best_val_dice: float
    checkpoint: Path


def train(
    model: nn.Module,
    config: ExperimentConfig,
    train_items: list[HRFImage],
    val_items: list[HRFImage],
    *,
    run_dir: Path,
    device: torch.device | str = "cuda",
    log: bool = True,
    unlabeled: Dataset[dict[str, Tensor]] | None = None,
) -> TrainOutcome:
    """Train, selecting the checkpoint with the best whole-image validation Dice.

    Args:
        unlabeled: optional pseudo-labeled dataset. When present its loss is
            added with a weight that ramps in over the first part of training.
            Everything else -- loss, optimiser, schedule, epoch budget, model
            selection -- is identical to the supervised arm, so the difference
            between the two really is only the unlabeled data. That is the
            control the 2024 comparison never had (finding S1-3).
    """
    device = torch.device(device)
    model = model.to(device)
    cfg = config.train

    dataset = PatchDataset(
        train_items,
        patch_size=cfg.patch_size,
        patches_per_image=cfg.patches_per_image,
        augment=True,
        seed=config.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        worker_init_fn=worker_init_fn if cfg.num_workers else None,
    )

    unlabeled_loader = None
    if unlabeled is not None:
        unlabeled_loader = DataLoader(
            unlabeled,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
            worker_init_fn=worker_init_fn if cfg.num_workers else None,
        )

    criterion = MaskedDiceBCELoss(dice_weight=cfg.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best.pt"
    history: list[EpochRecord] = []
    best_dice, best_epoch = -1.0, -1

    for epoch in range(cfg.epochs):
        started = time.perf_counter()
        model.train()
        running, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        weight = (
            config.semi.unlabeled_weight
            * ramp_up(epoch, cfg.epochs, fraction=config.semi.ramp_fraction)
            if unlabeled_loader is not None
            else 0.0
        )
        unlabeled_iter = (
            itertools.cycle(unlabeled_loader) if unlabeled_loader is not None else None
        )

        for step, batch in enumerate(loader):
            # Guard against audit finding S1-2. Training in eval mode still makes
            # the loss fall, so nothing else would reveal it.
            assert model.training, "the model left training mode mid-epoch"

            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            fov = batch["fov"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(images), labels, fov)
                if unlabeled_iter is not None and weight > 0.0:
                    extra = next(unlabeled_iter)
                    loss = loss + weight * criterion(
                        model(extra["image"].to(device, non_blocking=True)),
                        extra["label"].to(device, non_blocking=True),
                        extra["fov"].to(device, non_blocking=True),
                    )
                loss = loss / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % cfg.grad_accum_steps == 0 or step + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running += loss.item() * cfg.grad_accum_steps * images.shape[0]
            seen += images.shape[0]

        scheduler.step()
        train_loss = running / max(seen, 1)

        train_seconds = time.perf_counter() - started
        val_started = time.perf_counter()

        val_dice: float | None = None
        if (epoch + 1) % cfg.val_every == 0 or epoch + 1 == cfg.epochs:
            model.eval()
            val_dice = evaluate(
                model,
                val_items,
                device=device,
                tile=config.eval.tile,
                overlap=config.eval.overlap,
                threshold=config.eval.threshold,
                seed=config.seed,
            ).mean_dice
            if val_dice > best_dice:
                best_dice, best_epoch = val_dice, epoch
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_dice": val_dice,
                        "config": json.loads(config.model_dump_json()),
                    },
                    checkpoint,
                )

        val_seconds = time.perf_counter() - val_started
        history.append(
            EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                val_dice=val_dice,
                seconds=train_seconds,
                val_seconds=val_seconds,
            )
        )
        if log:
            shown = f"{val_dice:.4f}" if val_dice is not None else "-"
            extra = f"  w_unlab {weight:.2f}" if unlabeled_loader is not None else ""
            timing = f"  {train_seconds:5.1f}s"
            if val_dice is not None:
                timing += f" +{val_seconds:.0f}s val"
            # Timing in the log so "is this slower than last time" is a question
            # the log answers, rather than one that has to be felt.
            print(
                f"epoch {epoch:>3}  train_loss {train_loss:.4f}  "
                f"val_dice {shown}{extra}{timing}"
            )

    if best_epoch < 0:
        raise RuntimeError("training finished without a single validation pass")

    total = sum(r.seconds + r.val_seconds for r in history)
    if log:
        median = sorted(r.seconds for r in history)[len(history) // 2]
        print(
            f"finished in {total / 60:.1f} min — median {median:.1f}s per training epoch"
        )
    (run_dir / "history.json").write_text(
        json.dumps([vars(record) for record in history], indent=2) + "\n"
    )
    return TrainOutcome(
        history=history,
        best_epoch=best_epoch,
        best_val_dice=best_dice,
        checkpoint=checkpoint,
    )
