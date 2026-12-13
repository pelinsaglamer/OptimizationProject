"""MILP models. v0: single model, single operating point, time-shifting only.

v0 formulation
--------------
Sets      J jobs, T hourly slots, window T_j = [r_j, d_j]
Params    W_j   work of job j (output tokens)
          CI_t  grid carbon intensity (gCO2/kWh)
          P     power of one active GPU at the chosen operating point (W)
          theta throughput of one active GPU (tokens/s)
          N     number of GPUs in the cluster
Variables y_{j,t} >= 0        tokens of job j processed in slot t
          n_t in {0,...,N}    number of active GPUs in slot t (integer -> MILP)
Objective min sum_t CI_t * n_t * P * dt / 1000          [gCO2]
s.t.      sum_{t in T_j} y_{j,t} = W_j                  (completion)
          y_{j,t} = 0 for t not in T_j                   (release / deadline)
          sum_j y_{j,t} <= n_t * theta * 3600 * dt       (GPU capacity)

Using an integer GPU count n_t instead of one binary per GPU removes the symmetry
between identical GPUs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pulp


@dataclass
class Instance:
    work: np.ndarray        # W_j, tokens
    release: np.ndarray     # r_j, slot index
    deadline: np.ndarray    # d_j, slot index (inclusive)
    ci: np.ndarray          # CI_t, gCO2/kWh
    power_w: float          # P
    thr_tok_s: float        # theta
    n_gpus: int             # N
    dt_h: float = 1.0


@dataclass
class Solution:
    status: str
    carbon_kg: float
    energy_kwh: float
    active_gpus: np.ndarray
    tokens: np.ndarray      # tokens processed per slot
    runtime_s: float
    mip_gap: float | None


def solve_v0(inst: Instance, relax: bool = False, time_limit: float = 300,
             gap: float = 1e-3, msg: bool = False) -> Solution:
    J, T = len(inst.work), len(inst.ci)
    cap = inst.thr_tok_s * 3600 * inst.dt_h  # tokens per active GPU per slot
    prob = pulp.LpProblem("carbon_v0", pulp.LpMinimize)

    y = {(j, t): prob.add_variable(f"y_{j}_{t}", lowBound=0)
         for j in range(J) for t in range(inst.release[j], inst.deadline[j] + 1)}
    n = [prob.add_variable(f"n_{t}", lowBound=0, upBound=inst.n_gpus,
                         cat="Continuous" if relax else "Integer") for t in range(T)]

    kwh_per_gpu = inst.power_w * inst.dt_h / 1000
    prob += pulp.lpSum(inst.ci[t] * kwh_per_gpu * n[t] for t in range(T))

    for j in range(J):
        prob += pulp.lpSum(y[j, t] for t in range(inst.release[j], inst.deadline[j] + 1)) \
            == inst.work[j], f"complete_{j}"
    by_t: dict[int, list] = {t: [] for t in range(T)}
    for (j, t), v in y.items():
        by_t[t].append(v)
    for t in range(T):
        # work is scaled to GPU-slots to keep coefficients well conditioned
        prob += pulp.lpSum(by_t[t]) * (1.0 / cap) <= n[t], f"cap_{t}"

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap)
    t0 = time.perf_counter()
    stats = prob.solve(solver)
    runtime = time.perf_counter() - t0

    active = np.array([v.value() or 0.0 for v in n])
    tokens = np.array([sum(v.value() or 0.0 for v in by_t[t]) for t in range(T)])
    energy = float(active.sum() * kwh_per_gpu)
    obj = stats.objective if stats.objective is not None else float("nan")
    carbon = obj / 1000
    mip_gap = None
    if stats.best_bound is not None and obj:
        mip_gap = (obj - stats.best_bound) / abs(obj)
    return Solution(stats.status.name, carbon, energy, active, tokens, runtime, mip_gap)


# ---------------------------------------------------------------------------
# v1: + model selection (z_{j,m}) and a token-weighted average quality floor
# ---------------------------------------------------------------------------
"""
v1 formulation (adds to v0)
Sets      M models; model m runs as instances of g_m GPUs at a fixed operating point
Params    P_m, theta_m  power (W) and throughput (tok/s) of one instance of m
          q_m           quality score of m (Arena-Hard, Qwen3 report)
          Qbar          required token-weighted average quality
Variables y_{j,m,t} >= 0, z_{j,m} in {0,1}, n_{m,t} in {0,1,...} (instances of m)
Objective min sum_t CI_t sum_m P_m n_{m,t} dt / 1000
s.t.      sum_{m,t} y_{j,m,t} = W_j                       (completion)
          sum_t y_{j,m,t} <= W_j z_{j,m}                  (single model per job)
          sum_m z_{j,m} = 1
          sum_j y_{j,m,t} <= n_{m,t} theta_m 3600 dt      (capacity per model)
          sum_m g_m n_{m,t} <= N                          (cluster size)
          sum_j W_j sum_m q_m z_{j,m} >= Qbar sum_j W_j   (quality floor)
"""


@dataclass
class ModelSpec:
    name: str
    power_w: float      # per instance
    thr_tok_s: float    # per instance
    gpus: int           # GPUs per instance (tensor parallel degree)
    quality: float


@dataclass
class InstanceV1:
    work: np.ndarray
    release: np.ndarray
    deadline: np.ndarray
    ci: np.ndarray
    models: list[ModelSpec]
    n_gpus: int
    q_min: float          # Qbar
    dt_h: float = 1.0


@dataclass
class SolutionV1:
    status: str
    carbon_kg: float
    energy_kwh: float
    instances: np.ndarray   # (M, T) active instances
    tokens: np.ndarray      # (M, T) tokens processed
    choice: np.ndarray      # (J,) chosen model index
    avg_quality: float
    runtime_s: float
    mip_gap: float | None


def solve_v1(inst: InstanceV1, relax: bool = False, time_limit: float = 300,
             gap: float = 1e-3, msg: bool = False) -> SolutionV1:
    J, T, M = len(inst.work), len(inst.ci), len(inst.models)
    cat_int = "Continuous" if relax else "Integer"
    cat_bin = "Continuous" if relax else "Binary"
    prob = pulp.LpProblem("carbon_v1", pulp.LpMinimize)

    windows = [range(inst.release[j], inst.deadline[j] + 1) for j in range(J)]
    y = {(j, m, t): prob.add_variable(f"y_{j}_{m}_{t}", lowBound=0)
         for j in range(J) for m in range(M) for t in windows[j]}
    z = {(j, m): prob.add_variable(f"z_{j}_{m}", lowBound=0, upBound=1, cat=cat_bin)
         for j in range(J) for m in range(M)}
    n = {(m, t): prob.add_variable(f"n_{m}_{t}", lowBound=0,
                                   upBound=inst.n_gpus // inst.models[m].gpus, cat=cat_int)
         for m in range(M) for t in range(T)}

    kwh = [s.power_w * inst.dt_h / 1000 for s in inst.models]
    cap = [s.thr_tok_s * 3600 * inst.dt_h for s in inst.models]
    prob += pulp.lpSum(inst.ci[t] * kwh[m] * n[m, t] for m in range(M) for t in range(T))

    # Work is expressed in units of W_j inside per-job constraints for conditioning.
    for j in range(J):
        w = inst.work[j]
        prob += pulp.lpSum(y[j, m, t] for m in range(M) for t in windows[j]) * (1 / w) == 1
        prob += pulp.lpSum(z[j, m] for m in range(M)) == 1
        for m in range(M):
            prob += pulp.lpSum(y[j, m, t] for t in windows[j]) * (1 / w) <= z[j, m]

    by_mt: dict[tuple[int, int], list] = {(m, t): [] for m in range(M) for t in range(T)}
    for (j, m, t), v in y.items():
        by_mt[m, t].append(v)
    for m in range(M):
        for t in range(T):
            prob += pulp.lpSum(by_mt[m, t]) * (1 / cap[m]) <= n[m, t]
    for t in range(T):
        prob += pulp.lpSum(inst.models[m].gpus * n[m, t] for m in range(M)) <= inst.n_gpus

    share = inst.work / inst.work.sum()
    prob += pulp.lpSum(share[j] * inst.models[m].quality * z[j, m]
                       for j in range(J) for m in range(M)) >= inst.q_min

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap)
    t0 = time.perf_counter()
    stats = prob.solve(solver)
    runtime = time.perf_counter() - t0

    inst_mt = np.array([[n[m, t].value() or 0.0 for t in range(T)] for m in range(M)])
    tok_mt = np.array([[sum(v.value() or 0.0 for v in by_mt[m, t]) for t in range(T)]
                       for m in range(M)])
    zval = np.array([[z[j, m].value() or 0.0 for m in range(M)] for j in range(J)])
    q = np.array([s.quality for s in inst.models])
    obj = stats.objective if stats.objective is not None else float("nan")
    mip_gap = None
    if stats.best_bound is not None and obj:
        mip_gap = (obj - stats.best_bound) / abs(obj)
    energy = float((inst_mt * np.array(kwh)[:, None]).sum())
    return SolutionV1(stats.status.name, obj / 1000, energy, inst_mt, tok_mt,
                      zval.argmax(axis=1), float(share @ (zval @ q)), runtime, mip_gap)
