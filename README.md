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

```bash
bash scripts/run_all.sh                 # ~1.5-2 h on an 18-core Apple M5 Pro
SKIP_DOWNLOAD=1 bash scripts/run_all.sh # reuse data/raw
```

This runs the toy tests, every experiment (`results/*.csv`), the figures (`figures/`),
the graphical abstract (`abstract_graphic/`), the LaTeX tables and number macros
(`paper/generated/`, so no number in the paper is typed by hand) and compiles
`paper/20230808066_paper.pdf` with Tectonic.

| Paper item | Produced by |
|---|---|
| Table I (memory model) | `src/memory.py`, `src/tables.py` |
| Table II (sensitivity) | `experiments.py sens` |
| Table III (methods) | `experiments.py e1` |
| Table IV (ablation) | `experiments.py e7` |
| Fig. 1 | `figures.py f1` (EPİAŞ data) |
| Fig. 2 / 3 | `e4` scalability / `e5` forecast |
| Fig. 4 / 5 | `e2` slack (`figures.py f2`, `f7`) |
| Fig. 6 / 7 | `e6` seasons / `e3` quality |

## Layout

```
src/carbon.py        EPİAŞ generation -> hourly carbon intensity
src/workload.py      Azure trace -> hourly token demand
src/params.py        ML.ENERGY -> measured operating points
src/memory.py        weights + KV-cache memory model
src/scenario.py      builds instances from processed data
src/model_milp.py    MILP v0..v3 (PuLP + HiGHS)
src/heuristics.py    B1 FCFS, B2 greedy, M3 rolling horizon
src/experiments.py   E1-E7, sensitivity
tests/test_models.py hand-checked toy instances
```
