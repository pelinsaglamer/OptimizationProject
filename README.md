# Carbon-Aware Scheduling of Batch LLM Inference on the Turkish Grid

Term project for the Optimization course: a MILP that schedules deadline-constrained batch
LLM inference jobs over time, GPUs, models and batch-size operating points to minimize CO₂,
under GPU memory, power-cap and quality constraints. See [PLAN.md](PLAN.md) for the full plan.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in your free EPİAŞ account
```

## Data

```bash
.venv/bin/python scripts/download_data.py   # azure, mlenergy, epias -> data/raw/
.venv/bin/python src/params.py              # -> data/processed/operating_points.csv
```

| Data | Source | License / access |
|---|---|---|
| Hourly generation by source (Türkiye) | EPİAŞ Transparency Platform | Free account (TGT) |
| LLM request arrivals and token counts | Azure LLM Inference Trace 2024 | CC-BY |
| Power and throughput per (model, GPU, batch) | ML.ENERGY Leaderboard | Public |

## Reproducing the paper

`scripts/run_all.sh` (coming in Phase 4) regenerates every table and figure in the paper.
