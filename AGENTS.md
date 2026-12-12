# AGENTS.md

## Project Overview
This repository contains a PyTorch codebase for training, evaluating, and running inference on deep learning models, managed and built with Hatch.

- **Language & Runtime:** Python 3.14+ (`requires-python = ">=3.14"`)
- **Deep Learning Framework:** PyTorch (`torch`, `torchvision`, `torchaudio`)
- **Environment, Test, Lint & Build Tool:** `hatch` (`pyproject.toml` environments, scripts, and build backend)

## Directory Layout
- `src/<package_name>/` — Core library code (models, datasets, losses, training loop, inference)
- `tests/` — Unit and integration tests (CPU-friendly smoke tests)
- `outputs/` — Checkpoints, TensorBoard/W&B logs, and eval artifacts (gitignored)
- `dist/` — Build artifacts produced by `hatch build` (gitignored)

## Setup & Common Commands
Always run commands from the repository root using `hatch`.

- **Create / sync environment & install editable package:**
  `hatch env create` (or `hatch run python --version` to bootstrap the default environment)
- **Run unit & smoke tests:**
  `hatch run test` (or `hatch run pytest -q`)
- **Lint & type-check:**
  `hatch run lint:check` (or `hatch run ruff check . && hatch run ruff format --check . && hatch run mypy src tests`)
- **Format code:**
  `hatch run lint:fmt` (or `hatch run ruff check --fix . && hatch run ruff format .`)
- **Build package artifacts (sdist & wheel):**
  `hatch build`
- **Quick CPU training smoke test (2 steps, small batch):**
  `hatch run python scripts/train.py --config configs/debug_cpu.yaml trainer.max_steps=2 trainer.device=cpu`
- **Run evaluation on a checkpoint:**
  `hatch run python scripts/evaluate.py --config configs/base.yaml --checkpoint outputs/latest.pt`

## PyTorch & Engineering Conventions

### Reproducibility & Determinism
- Seed Python (`random`), NumPy (`np.random`), and PyTorch (`torch.manual_seed`, `torch.cuda.manual_seed_all`) via a shared `set_seed(seed)` utility at the start of training and evaluation.
- Document where deterministic algorithms (`torch.use_deterministic_algorithms(True)`) are enabled or disabled, as some CUDA operations lack deterministic implementations.
- Keep `DataLoader` multiprocessing behavior explicit (for example, accounting for `forkserver` vs. `fork` defaults in Python 3.14+) rather than assuming legacy defaults.

### Devices, Precision & Memory
- Never hardcode `.cuda()`; resolve devices centrally (e.g., `get_device()` supporting `cuda`, `mps`, and `cpu`).
- Use `torch.amp.autocast` and `GradScaler` cleanly when mixed precision (`fp16` / `bf16`) is enabled; prefer `bf16` on supported hardware.
- Detach tensors (`.detach().cpu().item()` or `.tolist()`) before logging metrics or converting to NumPy so computation graphs are not retained in memory.
- Keep `model.eval()` and `with torch.inference_mode():` active during validation, evaluation, and inference.

### Data Loading & Shapes
- Keep `Dataset.__getitem__` lightweight; do heavy augmentations or batch transforms in `collate_fn` or GPU/tensor pipelines where appropriate.
- Set `num_workers` and `pin_memory` via config rather than hardcoding values that break in restricted or CPU containers.
- Document expected tensor shapes and dtypes in docstrings or inline comments for non-trivial model blocks, losses, and collate functions (e.g., `(B, C, H, W)` float32).

### Checkpoints & Serialization
- Save structured checkpoint dicts containing at least `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict` (if used), `epoch`/`step`, `config`, and `best_metric`.
- Load checkpoints explicitly with `map_location=device` and `weights_only=True` when loading weights-only payloads.

## Boundaries & Guardrails
- **Do:** Run tests, linters/type-checks, and builds through `hatch` rather than invoking bare system/global tools directly.
- **Do:** Keep changes modular, follow existing typing and docstring conventions (including deferred annotations under Python 3.14+), and add lightweight tests for new data transforms, loss functions, or model blocks.
- **Do:** Verify changes with `hatch run test`, `hatch run lint:check`, and (when packaging changes occur) `hatch build` before finishing.
- **Ask first before:** Modifying multi-GPU / distributed training setup, changing default loss/metric definitions, altering dataset schemas, or adding new dependencies to `pyproject.toml`.
- **Never:** Commit model weights (`.pt`, `.pth`, `.safetensors`, `.ckpt`), datasets, API keys/secrets, build artifacts (`dist/`), or large files in `outputs/`.
- **Never:** Run full multi-hour/multi-GPU training runs unless explicitly instructed; use `debug_cpu.yaml` or small step/epoch limits for verification.