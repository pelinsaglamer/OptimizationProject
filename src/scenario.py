"""Build optimization instances from the processed real data.

Workload: Azure trace hours (UTC) are shifted to Türkiye local time (UTC+3) and aligned
with the same calendar hours of the EPİAŞ carbon-intensity series (12–18 May 2024).

Each trace hour h produces up to two jobs:
  * an interactive job  (fraction 1-beta of the demand): r = d = h, cannot be shifted;
  * a deferrable batch job (fraction beta):             r = h, d = h + slack.
The horizon is extended by `slack` hours after the last arrival (no new jobs arrive
there, but real CI values are used), so late jobs keep their full slack.

Scale: the trace volume is multiplied so that the mean demand equals
`utilization` x cluster capacity (the absolute Azure volume is far larger than a
single small cluster; the *shape* of the demand is what we keep).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from model_milp import Instance

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def load_inputs():
    wl = pd.read_csv(PROC / "azure_hourly.csv", parse_dates=["hour"]).set_index("hour")
    wl.index = wl.index.tz_convert("Europe/Istanbul")
    ci = pd.read_csv(PROC / "carbon_intensity_2024.csv")
    ci["time"] = pd.to_datetime(ci["time"], utc=True).dt.tz_convert("Europe/Istanbul")
    ci = ci.set_index("time")["ci_gco2_per_kwh"]
    ops = pd.read_csv(PROC / "operating_points.csv")
    return wl, ci, ops


def operating_point(ops: pd.DataFrame, model: str, gpu: str, batch: int, num_gpus: int = 1):
    row = ops[(ops.model == model) & (ops.gpu == gpu) & (ops.max_batch == batch)
              & (ops.num_gpus == num_gpus)]
    if len(row) != 1:
        raise ValueError(f"operating point not unique/found: {model} {gpu} bs={batch}")
    return row.iloc[0]


def build_instance(slack: int, beta: float = 0.5, utilization: float = 0.5,
                   n_gpus: int = 8, model: str = "Qwen/Qwen3-14B", gpu: str = "H100",
                   batch: int = 256, ci_offset_days: int = 0) -> Instance:
    wl, ci, ops = load_inputs()
    op = operating_point(ops, model, gpu, batch)
    cap_per_slot = op.throughput_tok_s * 3600 * n_gpus
    demand = wl["output_tokens"].to_numpy(dtype=float)
    demand = demand * (utilization * cap_per_slot / demand.mean())

    H = len(demand)
    start = wl.index[0] + pd.Timedelta(days=ci_offset_days)
    ci_series = ci.loc[start:].iloc[: H + slack].to_numpy()
    if len(ci_series) < H + slack:
        raise ValueError("carbon series too short for this horizon")

    work, rel, dl = [], [], []
    for h, w in enumerate(demand):
        if beta < 1:
            work.append((1 - beta) * w); rel.append(h); dl.append(h)
        if beta > 0:
            work.append(beta * w); rel.append(h); dl.append(h + slack)
    return Instance(np.array(work), np.array(rel), np.array(dl), ci_series,
                    float(op.power_w), float(op.throughput_tok_s), n_gpus)


MAIN_MODELS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"]


def model_specs(models=MAIN_MODELS, gpu: str = "H100", quality_col: str = "arena_hard"):
    """Most energy-efficient measured operating point of each model on `gpu`."""
    from model_milp import ModelSpec

    _, _, ops = load_inputs()
    qual = pd.read_csv(ROOT / "data" / "model_quality.csv").set_index("model")[quality_col]
    specs = []
    for m in models:
        cand = ops[(ops.model == m) & (ops.gpu == gpu)]
        best = cand.loc[cand.energy_j_per_tok.idxmin()]
        specs.append(ModelSpec(m, float(best.power_w), float(best.throughput_tok_s),
                               int(best.num_gpus), float(qual[m])))
    return specs


def build_instance_v1(slack: int, q_min: float, beta: float = 0.5, utilization: float = 0.5,
                      n_gpus: int = 8, models=MAIN_MODELS, ref_model: str = "Qwen/Qwen3-14B",
                      ci_offset_days: int = 0):
    """Same jobs as v0 (demand scaled to `utilization` of an all-`ref_model` cluster)."""
    from model_milp import InstanceV1

    specs = model_specs(models)
    ref = next(s for s in specs if s.name == ref_model)
    base = build_instance(slack, beta, utilization, n_gpus, model=ref_model,
                          ci_offset_days=ci_offset_days)
    # build_instance scaled with ref model at its batch=256 point; rescale to the spec used here
    _, _, ops = load_inputs()
    ref256 = operating_point(ops, ref_model, "H100", 256).throughput_tok_s
    work = base.work * (ref.thr_tok_s * n_gpus / ref.gpus) / (ref256 * n_gpus)
    return InstanceV1(work, base.release, base.deadline, base.ci, specs, n_gpus, q_min)


def build_instance_v2(slack: int, q_min: float, p_idle_w: float = 70.0,
                      start_h: float = 5 / 60, **kw):
    from model_milp import InstanceV2

    b = build_instance_v1(slack, q_min, **kw)
    return InstanceV2(b.work, b.release, b.deadline, b.ci, b.models, b.n_gpus, b.q_min,
                      p_idle_w=p_idle_w, start_h=start_h)


GPUS_PER_MODEL = {"Qwen/Qwen3-8B": 1, "Qwen/Qwen3-14B": 1, "Qwen/Qwen3-32B": 2}
AZURE_SEQ_LEN = 1738  # mean context + output tokens per request in the Azure 2024 trace


def models_v3(models=MAIN_MODELS, gpu: str = "H100", seq_len: float = AZURE_SEQ_LEN,
              quality_col: str = "arena_hard"):
    """All measured operating points of each model, with memory = weights + batch*L*kappa."""
    from memory import kv_bytes_per_token, weights_gb
    from model_milp import ModelV3, OpPoint

    _, _, ops = load_inputs()
    qual = pd.read_csv(ROOT / "data" / "model_quality.csv").set_index("model")[quality_col]
    out = []
    for m in models:
        g = GPUS_PER_MODEL[m]
        sub = ops[(ops.model == m) & (ops.gpu == gpu) & (ops.num_gpus == g)].sort_values("max_batch")
        pts = [OpPoint(int(r.max_batch), float(r.power_w), float(r.throughput_tok_s),
                       weights_gb(m) + r.max_batch * seq_len * kv_bytes_per_token(m) / 1e9)
               for r in sub.itertuples()]
        out.append(ModelV3(m, g, float(qual[m]), pts))
    return out


def build_instance_v3(slack: int, q_min: float, p_idle_w: float = 70.0,
                      start_h: float = 5 / 60, seq_len: float = AZURE_SEQ_LEN,
                      p_cap_frac: float | None = None, **kw):
    """p_cap_frac: power cap as a fraction of all GPUs at 700 W TDP (None = no cap)."""
    from model_milp import InstanceV3

    b = build_instance_v1(slack, q_min, **kw)
    cap = None if p_cap_frac is None else p_cap_frac * b.n_gpus * 700.0
    return InstanceV3(b.work, b.release, b.deadline, b.ci, models_v3(seq_len=seq_len),
                      b.n_gpus, q_min, p_idle_w=p_idle_w, start_h=start_h, p_cap_w=cap)
