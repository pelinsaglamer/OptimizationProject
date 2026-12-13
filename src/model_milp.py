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
    # x_{j,m,t} = y_{j,m,t} / W_j in [0,1]: fraction of job j served (keeps coefficients ~1)
    y = {(j, m, t): prob.add_variable(f"x_{j}_{m}_{t}", lowBound=0, upBound=1)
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
        prob += pulp.lpSum(y[j, m, t] for m in range(M) for t in windows[j]) == 1
        prob += pulp.lpSum(z[j, m] for m in range(M)) == 1
        for m in range(M):
            prob += pulp.lpSum(y[j, m, t] for t in windows[j]) <= z[j, m]

    by_mt: dict[tuple[int, int], list] = {(m, t): [] for m in range(M) for t in range(T)}
    for (j, m, t), v in y.items():
        by_mt[m, t].append((inst.work[j], v))
    for m in range(M):
        for t in range(T):
            prob += pulp.lpSum((w / cap[m]) * v for w, v in by_mt[m, t]) <= n[m, t]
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
    tok_mt = np.array([[sum(w * (v.value() or 0.0) for w, v in by_mt[m, t]) for t in range(T)]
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


# ---------------------------------------------------------------------------
# v2: + warm pool / model switching (unit-commitment structure)
# ---------------------------------------------------------------------------
"""
v2 formulation (adds to v1)
Variables k_{m,t} in {0,1,...}  warm instances of m (powered on, weights loaded)
          s_{m,t} >= 0          instances of m started (cold start + weight load) in t
Params    P_idle   idle power of one powered GPU (W)         [assumption, swept]
          tau      start-up time of one instance (h): full power, no output  [assumption]
          k_{m,-1} initial warm instances
s.t.      n_{m,t} <= k_{m,t}                                  (only warm instances serve)
          sum_m g_m k_{m,t} <= N                              (replaces v1 cluster constraint)
          s_{m,t} >= k_{m,t} - k_{m,t-1}                      (start-ups)
          sum_j y_{j,m,t} <= theta_m 3600 (n_{m,t} dt - tau s_{m,t})   (start-up eats capacity)
Objective min sum_t CI_t sum_m [ P_m n_{m,t} dt + P_idle g_m (k_{m,t} - n_{m,t}) dt
                                 + P_m tau s_{m,t} ] / 1000
With P_idle = 0, tau = 0 and k unconstrained, v2 reduces to v1 (checked in tests).
Memory: each (m, g_m, batch) operating point satisfies
          B_m + batch * L * kappa_m <= g_m * Mem * eta
(weights + KV cache); see src/memory.py, validated against ML.ENERGY max batch sizes.
"""


@dataclass
class InstanceV2(InstanceV1):
    p_idle_w: float = 70.0
    start_h: float = 5 / 60
    k0: np.ndarray | None = None   # initial warm instances per model (default 0)


@dataclass
class SolutionV2(SolutionV1):
    warm: np.ndarray | None = None     # (M, T)
    starts: np.ndarray | None = None   # (M, T)


def solve_v2(inst: InstanceV2, relax: bool = False, time_limit: float = 300,
             gap: float = 1e-3, msg: bool = False) -> SolutionV2:
    J, T, M = len(inst.work), len(inst.ci), len(inst.models)
    cat_int = "Continuous" if relax else "Integer"
    cat_bin = "Continuous" if relax else "Binary"
    k0 = np.zeros(M) if inst.k0 is None else np.asarray(inst.k0, dtype=float)
    prob = pulp.LpProblem("carbon_v2", pulp.LpMinimize)

    windows = [range(inst.release[j], inst.deadline[j] + 1) for j in range(J)]
    ub = [inst.n_gpus // s.gpus for s in inst.models]
    # x_{j,m,t} = y_{j,m,t} / W_j in [0,1]: fraction of job j served (keeps coefficients ~1)
    y = {(j, m, t): prob.add_variable(f"x_{j}_{m}_{t}", lowBound=0, upBound=1)
         for j in range(J) for m in range(M) for t in windows[j]}
    z = {(j, m): prob.add_variable(f"z_{j}_{m}", lowBound=0, upBound=1, cat=cat_bin)
         for j in range(J) for m in range(M)}
    n = {(m, t): prob.add_variable(f"n_{m}_{t}", lowBound=0, upBound=ub[m], cat=cat_int)
         for m in range(M) for t in range(T)}
    k = {(m, t): prob.add_variable(f"k_{m}_{t}", lowBound=0, upBound=ub[m], cat=cat_int)
         for m in range(M) for t in range(T)}
    s = {(m, t): prob.add_variable(f"s_{m}_{t}", lowBound=0, upBound=ub[m])
         for m in range(M) for t in range(T)}

    dt = inst.dt_h
    P = [sp.power_w for sp in inst.models]
    G = [sp.gpus for sp in inst.models]
    prob += pulp.lpSum(
        inst.ci[t] / 1000 * (
            P[m] * dt / 1000 * n[m, t]
            + inst.p_idle_w * G[m] * dt / 1000 * (k[m, t] - n[m, t])
            + P[m] * inst.start_h / 1000 * s[m, t])
        for m in range(M) for t in range(T)) * 1000  # keep objective in gCO2

    for j in range(J):
        prob += pulp.lpSum(y[j, m, t] for m in range(M) for t in windows[j]) == 1
        prob += pulp.lpSum(z[j, m] for m in range(M)) == 1
        for m in range(M):
            prob += pulp.lpSum(y[j, m, t] for t in windows[j]) <= z[j, m]

    by_mt: dict[tuple[int, int], list] = {(m, t): [] for m in range(M) for t in range(T)}
    for (j, m, t), v in y.items():
        by_mt[m, t].append((inst.work[j], v))
    for m in range(M):
        cap_h = inst.models[m].thr_tok_s * 3600  # tokens per instance-hour
        for t in range(T):
            prob += pulp.lpSum((w / (cap_h * dt)) * v for w, v in by_mt[m, t]) \
                <= n[m, t] - (inst.start_h / dt) * s[m, t]
            prob += n[m, t] <= k[m, t]
            prev = k0[m] if t == 0 else k[m, t - 1]
            prob += s[m, t] >= k[m, t] - prev
    for t in range(T):
        prob += pulp.lpSum(G[m] * k[m, t] for m in range(M)) <= inst.n_gpus

    share = inst.work / inst.work.sum()
    prob += pulp.lpSum(share[j] * inst.models[m].quality * z[j, m]
                       for j in range(J) for m in range(M)) >= inst.q_min

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap)
    t0 = time.perf_counter()
    stats = prob.solve(solver)
    runtime = time.perf_counter() - t0

    val = lambda d: np.array([[d[m, t].value() or 0.0 for t in range(T)] for m in range(M)])  # noqa: E731
    n_mt, k_mt, s_mt = val(n), val(k), val(s)
    tok_mt = np.array([[sum(w * (v.value() or 0.0) for w, v in by_mt[m, t]) for t in range(T)]
                       for m in range(M)])
    zval = np.array([[z[j, m].value() or 0.0 for m in range(M)] for j in range(J)])
    q = np.array([sp.quality for sp in inst.models])
    obj = stats.objective if stats.objective is not None else float("nan")
    mip_gap = None
    if stats.best_bound is not None and obj:
        mip_gap = (obj - stats.best_bound) / abs(obj)
    Pa, Ga = np.array(P)[:, None], np.array(G)[:, None]
    energy = float((Pa * n_mt * dt + inst.p_idle_w * Ga * (k_mt - n_mt) * dt
                    + Pa * inst.start_h * s_mt).sum() / 1000)
    return SolutionV2(stats.status.name, obj / 1000, energy, n_mt, tok_mt, zval.argmax(axis=1),
                      float(share @ (zval @ q)), runtime, mip_gap, k_mt, s_mt)


# ---------------------------------------------------------------------------
# v3: + operating-point (batch size) choice, memory constraint, power cap
# ---------------------------------------------------------------------------
"""
v3 formulation (adds to v2)
Sets      B_m   measured operating points (max batch b) of model m, all on g_m GPUs
Params    P_{m,b}, theta_{m,b}   measured power / throughput (ML.ENERGY)
          Mem_b = B_m + b L kappa_m   memory of an instance at point b (weights + KV cache)
          P_cap                       cluster power cap (W)
Variables n_{m,b,t} in {0,1,...}  active instances of m at operating point b
s.t.      sum_b n_{m,b,t} <= k_{m,t}
          Mem_b * n_{m,b,t} <= g_m Mem eta * n_{m,b,t}      (memory; = fixing n_{m,b,t}=0
                                                             for points that do not fit)
          sum_j W_j x_{j,m,t} <= 3600 (dt sum_b theta_{m,b} n_{m,b,t} - tau theta_m^max s_{m,t})
          sum_m [ sum_b P_{m,b} n_{m,b,t} + P_idle g_m (k_{m,t} - sum_b n_{m,b,t})
                  + P_m^max (tau/dt) s_{m,t} ] <= P_cap   (power cap)
Objective as v2 with P_m n_{m,t} replaced by sum_b P_{m,b} n_{m,b,t}.
"""


@dataclass
class OpPoint:
    batch: int
    power_w: float
    thr_tok_s: float
    mem_gb: float = 0.0


@dataclass
class ModelV3:
    name: str
    gpus: int
    quality: float
    points: list[OpPoint]


@dataclass
class InstanceV3:
    work: np.ndarray
    release: np.ndarray
    deadline: np.ndarray
    ci: np.ndarray
    models: list[ModelV3]
    n_gpus: int
    q_min: float
    p_idle_w: float = 70.0
    start_h: float = 5 / 60
    gpu_mem_gb: float = 80.0
    mem_eta: float = 0.9
    p_cap_w: float | None = None
    k0: np.ndarray | None = None
    dt_h: float = 1.0
    fixed_choice: np.ndarray | None = None   # (J,) model index fixed for job j, -1 = free
    q_weight: np.ndarray | None = None       # (J,) weights of the quality floor (default W_j)
    q_fixed: tuple[float, float] = (0.0, 0.0)  # (sum W, sum W*q) of jobs decided outside
    slot_cap_frac: np.ndarray | None = None  # (T,) usable share of capacity per slot (default 1)


@dataclass
class SolutionV3:
    status: str
    carbon_kg: float
    energy_kwh: float
    tokens: np.ndarray        # (M, T)
    active: np.ndarray        # (M, T) active instances (all points)
    warm: np.ndarray          # (M, T)
    starts: np.ndarray        # (M, T)
    batch_mix: dict           # (m, batch) -> instance-hours
    power_w: np.ndarray       # (T,) cluster power
    choice: np.ndarray
    avg_quality: float
    runtime_s: float
    mip_gap: float | None
    job_slot: np.ndarray | None = None   # (J, T) tokens of job j served in slot t


def solve_v3(inst: InstanceV3, relax: bool = False, time_limit: float = 300,
             gap: float = 1e-3, msg: bool = False) -> SolutionV3:
    J, T, M = len(inst.work), len(inst.ci), len(inst.models)
    cat_int = "Continuous" if relax else "Integer"
    cat_bin = "Continuous" if relax else "Binary"
    k0 = np.zeros(M) if inst.k0 is None else np.asarray(inst.k0, dtype=float)
    dt = inst.dt_h
    prob = pulp.LpProblem("carbon_v3", pulp.LpMinimize)

    # memory constraint: operating points that do not fit are fixed to zero
    pts = {m: [b for b, p in enumerate(inst.models[m].points)
               if p.mem_gb <= inst.models[m].gpus * inst.gpu_mem_gb * inst.mem_eta]
           for m in range(M)}
    for m in range(M):
        if not pts[m]:
            raise ValueError(f"no operating point of {inst.models[m].name} fits in memory")
    G = [md.gpus for md in inst.models]
    ub = [inst.n_gpus // g for g in G]
    thr_max = [max(inst.models[m].points[b].thr_tok_s for b in pts[m]) for m in range(M)]
    p_max = [max(inst.models[m].points[b].power_w for b in pts[m]) for m in range(M)]

    windows = [range(inst.release[j], inst.deadline[j] + 1) for j in range(J)]
    x = {(j, m, t): prob.add_variable(f"x_{j}_{m}_{t}", lowBound=0, upBound=1)
         for j in range(J) for m in range(M) for t in windows[j]}
    z = {(j, m): prob.add_variable(f"z_{j}_{m}", lowBound=0, upBound=1, cat=cat_bin)
         for j in range(J) for m in range(M)}
    n = {(m, b, t): prob.add_variable(f"n_{m}_{b}_{t}", lowBound=0, upBound=ub[m], cat=cat_int)
         for m in range(M) for b in pts[m] for t in range(T)}
    k = {(m, t): prob.add_variable(f"k_{m}_{t}", lowBound=0, upBound=ub[m], cat=cat_int)
         for m in range(M) for t in range(T)}
    s = {(m, t): prob.add_variable(f"s_{m}_{t}", lowBound=0, upBound=ub[m])
         for m in range(M) for t in range(T)}

    def power_expr(m, t):  # W
        P = inst.models[m].points
        act = pulp.lpSum(n[m, b, t] for b in pts[m])
        return (pulp.lpSum(P[b].power_w * n[m, b, t] for b in pts[m])
                + inst.p_idle_w * G[m] * (k[m, t] - act)
                + p_max[m] * (inst.start_h / dt) * s[m, t])

    prob += pulp.lpSum(inst.ci[t] * dt / 1000 * power_expr(m, t)
                       for m in range(M) for t in range(T))

    for j in range(J):
        prob += pulp.lpSum(x[j, m, t] for m in range(M) for t in windows[j]) == 1
        prob += pulp.lpSum(z[j, m] for m in range(M)) == 1
        for m in range(M):
            prob += pulp.lpSum(x[j, m, t] for t in windows[j]) <= z[j, m]
        if inst.fixed_choice is not None and inst.fixed_choice[j] >= 0:
            prob += z[j, int(inst.fixed_choice[j])] == 1

    by_mt: dict[tuple[int, int], list] = {(m, t): [] for m in range(M) for t in range(T)}
    for (j, m, t), v in x.items():
        by_mt[m, t].append((inst.work[j], v))
    for m in range(M):
        ref = thr_max[m] * 3600 * dt  # tokens of one full-speed instance-slot (scaling unit)
        P = inst.models[m].points
        for t in range(T):
            frac = 1.0 if inst.slot_cap_frac is None else float(inst.slot_cap_frac[t])
            prob += (pulp.lpSum((w / ref) * v for w, v in by_mt[m, t])
                     <= pulp.lpSum((frac * P[b].thr_tok_s / thr_max[m]) * n[m, b, t]
                                   for b in pts[m])
                     - (inst.start_h / dt) * s[m, t])
            prob += pulp.lpSum(n[m, b, t] for b in pts[m]) <= k[m, t]
            prev = k0[m] if t == 0 else k[m, t - 1]
            prob += s[m, t] >= k[m, t] - prev
    for t in range(T):
        prob += pulp.lpSum(G[m] * k[m, t] for m in range(M)) <= inst.n_gpus
        if inst.p_cap_w is not None:
            prob += pulp.lpSum(power_expr(m, t) for m in range(M)) * (1 / inst.p_cap_w) <= 1

    # quality floor, cumulative over jobs decided earlier (rolling horizon) and jobs here:
    #   (sum_fixed W q + sum_j w_j sum_m q_m z_jm) >= Qbar (sum_fixed W + sum_j w_j)
    qw = inst.work if inst.q_weight is None else inst.q_weight
    fw, fwq = inst.q_fixed
    norm = qw.sum() + fw
    share = qw / qw.sum() if qw.sum() > 0 else qw
    if norm > 0:
        prob += pulp.lpSum((qw[j] / norm) * inst.models[m].quality * z[j, m]
                           for j in range(J) for m in range(M)) >= inst.q_min - fwq / norm

    solver = pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap)
    t0 = time.perf_counter()
    stats = prob.solve(solver)
    runtime = time.perf_counter() - t0

    V = lambda v: v.value() or 0.0  # noqa: E731
    tok = np.array([[sum(w * V(v) for w, v in by_mt[m, t]) for t in range(T)] for m in range(M)])
    act = np.array([[sum(V(n[m, b, t]) for b in pts[m]) for t in range(T)] for m in range(M)])
    warm = np.array([[V(k[m, t]) for t in range(T)] for m in range(M)])
    st = np.array([[V(s[m, t]) for t in range(T)] for m in range(M)])
    mix = {(inst.models[m].name, inst.models[m].points[b].batch):
           sum(V(n[m, b, t]) for t in range(T)) for m in range(M) for b in pts[m]}
    pw = np.array([sum(sum(inst.models[m].points[b].power_w * V(n[m, b, t]) for b in pts[m])
                       + inst.p_idle_w * G[m] * (warm[m, t] - act[m, t])
                       + p_max[m] * (inst.start_h / dt) * st[m, t] for m in range(M))
                   for t in range(T)])
    zval = np.array([[V(z[j, m]) for m in range(M)] for j in range(J)])
    q = np.array([md.quality for md in inst.models])
    job_slot = np.zeros((J, T))
    for (j, m, t), v in x.items():
        job_slot[j, t] += inst.work[j] * V(v)
    obj = stats.objective if stats.objective is not None else float("nan")
    mip_gap = None
    if stats.best_bound is not None and obj:
        mip_gap = (obj - stats.best_bound) / abs(obj)
    return SolutionV3(stats.status.name, obj / 1000, float(pw.sum() * dt / 1000), tok, act,
                      warm, st, mix, pw, zval.argmax(axis=1), float(share @ (zval @ q)),
                      runtime, mip_gap, job_slot)
