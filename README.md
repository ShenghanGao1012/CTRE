# Contextual Token Rotation Ensembles

This repository contains the implementation and experiment pipeline for Contextual Token Rotation Ensembles (CTRE).

## Installation

Python 3.13 and an NVIDIA GPU with CUDA 12.4 are recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r environment.txt
```

Linux:

```bash
source .venv/bin/activate
pip install -r environment.txt
```

## Datasets

Download and cache all datasets used in the paper:

```bash
python download_paper_datasets.py
```

Download one dataset:

```bash
python download_paper_datasets.py --dataset isolet
```

Cached datasets are stored under `data/` and are reused by later runs.

## Run CTRE

Run the complete paper experiment for one dataset:

```bash
python -u run_paper_experiments.py --dataset isolet --device cuda
```

Run every regression and classification experiment reported in the paper:

```bash
python -u run_paper_experiments.py --device cuda
```

Run a short end-to-end smoke test:

```bash
python -u run_paper_experiments.py --dataset california_housing --device cuda --quick
```

The pipeline performs CTRE hyperparameter tuning, final evaluation on the paper splits, the paper ablations where applicable, and tuned baseline evaluation. Interrupted runs can be continued with the same command because intermediate results are stored under `results/<dataset>/`.

The complete search spaces and selected parameters are listed in [EXPERIMENT_PARAMETERS.md](EXPERIMENT_PARAMETERS.md).
