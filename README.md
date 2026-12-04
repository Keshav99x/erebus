# Erebus

A research prototype for **communication-efficient cooperative perception for underwater robot swarms**. It studies how agents can exchange compact object detections under byte budgets, packet loss and delivery deadlines.

The current cooperative benchmark uses three overlapping crops of the same underwater image as simulated agent views. Known crop transforms align detections in a shared image coordinate system. This is a static 2D engineering proxy; real multi-camera geometry, acoustic hardware, navigation and swarm control remain future work.

## Capabilities

- Audited dataset preparation with clipped boxes, grouped splits and a label-free selection index.
- Local image/video inference, training and per-class validation with explicit CUDA/CPU selection.
- Binary detection messages, sender-local selection policies and exact header-inclusive byte caps.
- Local-only, unrestricted, cutoff-matched, random, confidence-first and confidence/diversity comparisons.
- Seeded synthetic packet erasure, delay and deadlines; only on-time packets reach fusion.
- Deterministic fusion with source provenance, fixed-threshold cooperative evaluation and independent replay verification.
- Automated tests that construct synthetic fixtures without bundled datasets or weights.

Cooperative evaluation currently reports fixed-confidence/IoU counts. Formal cooperative AP-versus-bytes and broader confirmation experiments remain future work. The separate detector evaluator supports AP. No universal policy advantage or physical underwater performance is established.

## Setup

Use Python 3.12 from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m erebus --help
python -m pytest -q
```

`requirements.txt` records the validated environment's core versions. PyTorch/torchvision wheels must be available and compatible with the target platform and intended CUDA runtime; choose the matching wheel source before installing. Tests can run on CPU. No model inference runs at import time, and this repository does not install system drivers.

## Repository structure

```text
erebus/                 CLI, data/model workflows and runtime utilities
  cooperative/          Views, codec, policies, delivery, fusion and evaluation
configs/                Example training/replay/budget/channel configurations
scripts/                Experiment runners, summaries and independent verifiers
  check_repository.py   Review the tracked publication boundary
tests/                 Synthetic fixtures and automated checks
docs/                  Usage, architecture and external-asset requirements
```

See [usage](docs/USAGE.md), [architecture](docs/ARCHITECTURE.md) and [external assets](docs/ASSETS.md).

## External assets and publication boundary

This repository contains source code, tests, example configurations and essential documentation. Datasets, annotations, split manifests, selected-image lists, weights, cached predictions, packets, experiment outputs, machine audits, private work logs and credentials are excluded. References to local asset paths in code/configurations do not supply those assets. Full experiments require separately obtained, authorized inputs and matching provenance.

Repository-relative paths resolve from the checkout when used with the editable installation above. Set `EREBUS_ROOT` to an existing workspace when running the installed package elsewhere. Outputs must use fresh directories; original datasets/checkpoints are preserved. Cooperative engineering commands accept validation inputs only; final-test evaluation requires a separate explicit opt-in in the detector evaluator.

Before committing, review the actual staged diff and run:

```bash
python scripts/check_repository.py
```

The checker enforces the source-only file layout and detects several common secret formats; it does not guarantee detection of every possible sensitive value.
