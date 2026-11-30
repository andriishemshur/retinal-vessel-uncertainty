# Setting up the training PC (Windows + RTX 3060 Ti)

The PC is the training box: it runs experiments and pushes results. Code is
written on the MacBook. This guide sets up WSL2, which is recommended over native
Windows for three reasons: CUDA works fully inside it, the environment matches
the GitHub Actions CI (so "works on my machine" cannot happen), and Linux-based
local inference is exactly what the target role describes.

## 1. NVIDIA driver (on Windows, not in WSL)

Install or update the standard NVIDIA driver for the 3060 Ti on **Windows**.
Recent drivers include WSL CUDA support.

**Do not install an NVIDIA driver inside WSL.** It would shadow the Windows one
and break GPU access. This is the single most common way to get this wrong.

## 2. Install WSL2

In PowerShell **as Administrator**:

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot if prompted, then set a username and password when Ubuntu first starts.

Verify the GPU is visible from inside Ubuntu:

```bash
nvidia-smi
```

You should see the 3060 Ti and 8192 MiB of memory. If this fails, the Windows
driver is too old -- update it before going further.

## 3. Tooling inside WSL

```bash
sudo apt update && sudo apt install -y git build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.bashrc
```

## 4. Clone the repository

**Put it in the WSL filesystem, not under `/mnt/c/`.** Crossing the
Windows/Linux filesystem boundary makes file I/O roughly an order of magnitude
slower, which matters a great deal when a DataLoader is reading image patches.

```bash
cd ~
git clone git@github.com:<user>/retinal-vessel-uncertainty.git
cd retinal-vessel-uncertainty
uv sync --extra dev --extra torch
```

Confirm PyTorch sees the GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `True NVIDIA GeForce RTX 3060 Ti`

## 5. Datasets

Also inside the WSL filesystem, and outside the repository:

```bash
mkdir -p ~/data/{hrf,rfmid,drive,chase_db1,stare}
```

| Dataset | Role | Source |
|---|---|---|
| HRF | primary: train + in-distribution test | www5.cs.fau.de/research/data/fundus-images/ |
| RFMiD | unlabeled pool | Kaggle: andrewmvd/retinal-disease-classification |
| DRIVE, CHASE_DB1, STARE | out-of-distribution test only | needed from Phase 5 |

Point the code at them with `RVU_DATA_ROOT=~/data`, or the `data.root` config
field. Datasets are gitignored and never leave the PC.

## 6. Working rhythm

```bash
git pull                      # take the code written on the Mac
uv run rvu train --config configs/<experiment>.yaml
git add runs/ && git commit -m "runs: <experiment>" && git push
```

Checkpoints stay on the PC; manifests, metrics and plots are what get committed.

## Memory budget

The 3060 Ti has 8 GB. Baseline U-Net training on patches fits comfortably. The
foundation-model fine-tunes in Phase 4 use LoRA with gradient accumulation to
stay inside it. If a run hits CUDA OOM, reduce `train.batch_size` and raise
`train.grad_accum_steps` by the same factor -- the effective batch size is
unchanged, so results stay comparable.

## Optional: Claude Code on the PC

From Phase 2 onward, training runs start failing in ways that are quickest to fix
where they happen -- CUDA OOM, shape mismatches, a corrupt image in the pool.
Running Claude Code inside WSL on this machine turns a five-step round trip
through the Mac into a one-minute local fix. It reads `CLAUDE.md` at the
repository root, so it picks up the project's rules without needing the
conversation they came from.
