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
