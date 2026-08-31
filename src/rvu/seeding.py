"""One place that makes a run reproducible.

Finding S2-4 of the 2024 audit: only `train_test_split` was seeded, so weight
initialisation, augmentation, crop coordinates and the DataLoader workers all
varied between runs and no result could be reproduced.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed python, numpy and -- if it is installed -- torch and CUDA.

    Args:
        deterministic: also ask cuDNN for deterministic kernels. This costs some
            throughput and is worth it: an experiment whose conclusion depends on
            kernel scheduling is not an experiment. Turn it off only for a
            deliberate throughput run whose numbers are not reported.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # the Mac side runs tests and linting without torch
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible stream.

    Without this each worker inherits the parent's seed and, in the default
    fork start method, several workers can draw the *same* augmentations --
    silently reducing the diversity the augmentation was added to provide.
    """
    import torch

    base: Any = torch.initial_seed() % 2**32
    np.random.seed(base + worker_id)
    random.seed(base + worker_id)
