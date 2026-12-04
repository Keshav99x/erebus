# Usage

Run from the repository root with its Python environment active. See [external assets](ASSETS.md) before running data/model experiments. `python -m erebus --help` lists commands. The optional editable installation also supplies the `erebus` executable.

## Environment and tests

```bash
python -m erebus doctor --require-cuda
python -m pytest -q
```

Doctor writes local environment metadata and checks actual GPU arithmetic. Omit `--require-cuda` to inspect an environment without requiring a GPU. Tests construct their own synthetic fixtures and do not require external datasets or trained weights.

## Data and detector

```bash
python -m erebus prepare-data --dry-run
python -m erebus prepare-data
python -m erebus audit-data --output artifacts/data-audit.json
python -m erebus infer --model path/to/local/model.pt --source path/to/local/image.jpg --output artifacts/inference/example --device auto
python -m erebus train --config configs/baseline.yaml --output artifacts/train/example --device auto
python -m erebus evaluate --model artifacts/train/example/yolo/weights/best.pt --output artifacts/evaluation/example --split val --device auto
```

Supply assets locally and adjust config model/data paths as needed. `--device cpu` requests CPU; `--device 0` explicitly requires CUDA device zero. Fresh outputs prevent silently overwriting earlier evidence. The detector evaluator requires `--final-test` to unlock `--split test`; do not use it during tuning. Missing or mismatched checkpoint lineage fails unless an explicit historical diagnostic is requested.

Training-image acquisition (`score-pool`, `select`, `scripts/run_acquisition_pilot.py`) is a separate workflow from choosing runtime communication messages. It operates only on training candidates and never consumes hidden candidate labels for ranking.

## Cooperative replay

Use a private copy of `configs/cooperative_replay.yaml` with its model path pointing at the completed matching training checkpoint. The following commands build fresh compatible cache/budget/channel runs:

```bash
python -m erebus cooperative-replay --config configs/cooperative_replay.yaml --output artifacts/cooperative/replay-example --device auto
python -m erebus cooperative-replay --config configs/cooperative_replay.yaml --output artifacts/cooperative/replay-example-repeat --cache artifacts/cooperative/replay-example/observations.json
python -m erebus cooperative-budget --cache artifacts/cooperative/replay-example/observations.json --output artifacts/cooperative/budget-example
python -m erebus cooperative-budget --cache artifacts/cooperative/replay-example/observations.json --output artifacts/cooperative/budget-example-repeat
python -m erebus cooperative-channel --budget-run artifacts/cooperative/budget-example --output artifacts/cooperative/channel-example
python -m erebus cooperative-channel --budget-run artifacts/cooperative/budget-example --output artifacts/cooperative/channel-example-repeat
```

Use the same replay config for original collection and cached repetition. Cooperative engineering runners accept validation-only configurations; there is no final-test override. Budget/channel commands reuse frozen observations and do not run inference again. All source run records, checkpoint/data assets and provenance must remain available.

## Independent verification and summaries

```bash
python scripts/verify_cooperative_budget.py --run artifacts/cooperative/budget-example --repeat artifacts/cooperative/budget-example-repeat
python scripts/verify_cooperative_channel.py --run artifacts/cooperative/channel-example --repeat artifacts/cooperative/channel-example-repeat
python scripts/summarize_cooperative_replay.py --run artifacts/cooperative/replay-example
python scripts/summarize_cooperative_budget.py --run artifacts/cooperative/budget-example
python scripts/summarize_cooperative_channel.py --run artifacts/cooperative/channel-example
```

Summaries, plots, packet bytes and result records remain local under `artifacts/`. Fixed-threshold cooperative metrics, synthetic crops and assumed channel conditions do not establish AP, real multi-camera geometry, physical acoustic behavior or robot control. See [architecture](ARCHITECTURE.md) for the scope and information boundaries.
