"""Baselines (B1, B2) and the rolling-horizon method (M3) for the v3 problem.

All methods are scored with the same cost model as the v3 MILP: measured power of each
(model, batch) operating point, idle power, start-up time, memory-feasible points only.

B1  FCFS, carbon-agnostic: every job runs in its release slot, one model for all jobs
    (the cheapest model that meets the quality floor on its own).
B2  Greedy carbon-aware (EDF + lowest-CI slots): fixed jobs first, then deferrable jobs
    in earliest-deadline order, each filling the lowest-CI slots of its window up to the
    cluster's capacity at the largest memory-feasible batch.
M3  Rolling horizon: re-solve the v3 MILP every `step` hours over the jobs released in the
    next `lookahead` hours (until their deadlines), commit the first `step` hours.

B1 and B2 decide only *when* and *which model*; the GPU dispatch (instances, batch points,
start-ups) is then done by `dispatch`, a greedy rule: as many instances as possible at the
largest feasible batch and the cheapest point that covers the remainder.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from model_milp import InstanceV3, solve_v3


@dataclass
class HeuristicResult:
    name: str
    feasible: bool
    carbon_kg: float
    energy_kwh: float
    starts: float
    power_w: np.ndarray
    tokens: np.ndarray        # (M, T)
    avg_quality: float
    runtime_s: float
    note: str = ""


def _feasible_points(inst: InstanceV3, m: int):
    md = inst.models[m]
    return [p for p in md.points if p.mem_gb <= md.gpus * inst.gpu_mem_gb * inst.mem_eta]


def dispatch(inst: InstanceV3, tok_mt: np.ndarray, name: str, choice: np.ndarray,
             runtime_s: float) -> HeuristicResult:
    """Greedy GPU dispatch of a given token assignment; returns the v3 cost."""
    M, T = tok_mt.shape
    dt, tau = inst.dt_h, inst.start_h
    power = np.zeros(T)
    gpus_used = np.zeros(T)
    starts_total = 0.0
    feasible, note = True, ""
    for m in range(M):
        pts = _feasible_points(inst, m)
        cap = {id(p): p.thr_tok_s * 3600 * dt for p in pts}
        best = max(pts, key=lambda p: p.thr_tok_s)
        c_max = cap[id(best)]
        k_prev = 0 if inst.k0 is None else int(inst.k0[m])
        for t in range(T):
            demand = tok_mt[m, t]
            n_full, chosen, s = 0, None, 0
            for _ in range(5):  # start-ups eat capacity: iterate to a fixed point
                need = demand + s * (tau / dt) * c_max
                n_full = int(need // c_max)
                rem = need - n_full * c_max
                chosen = None
                if rem > 1e-9:
                    fit = [p for p in pts if cap[id(p)] >= rem]
                    chosen = min(fit, key=lambda p: p.power_w)
                n = n_full + (chosen is not None)
                s_new = max(0, n - k_prev)
                if s_new == s:
                    break
                s = s_new
            n = n_full + (chosen is not None)
            pw = n_full * best.power_w + (chosen.power_w if chosen else 0.0)
            pw += best.power_w * (tau / dt) * s
            power[t] += pw
            gpus_used[t] += n * inst.models[m].gpus
            starts_total += s
            k_prev = n  # idle instances are powered off immediately
    if (gpus_used > inst.n_gpus + 1e-9).any():
        feasible, note = False, f"needs up to {gpus_used.max():.0f} GPUs"
    if inst.p_cap_w is not None and (power > inst.p_cap_w + 1e-6).any():
        feasible, note = False, (note + "; " if note else "") + "power cap exceeded"
    carbon = float((inst.ci[:T] * power * dt).sum() / 1e6)
    q = np.array([md.quality for md in inst.models])
    share = inst.work / inst.work.sum()
    return HeuristicResult(name, feasible, carbon, float(power.sum() * dt / 1000), starts_total,
                           power, tok_mt, float(share @ q[choice]), runtime_s, note)


def _single_model(inst: InstanceV3) -> int:
    """Cheapest (lowest J/token at its best feasible point) model meeting the floor alone."""
    ok = [m for m, md in enumerate(inst.models) if md.quality >= inst.q_min - 1e-9]
    if not ok:
        raise ValueError("no single model meets the quality floor")

    def j_per_tok(m):
        p = max(_feasible_points(inst, m), key=lambda p: p.thr_tok_s)
        return p.power_w / p.thr_tok_s
    return min(ok, key=j_per_tok)


def fcfs(inst: InstanceV3) -> HeuristicResult:
    t0 = time.perf_counter()
    m = _single_model(inst)
    tok = np.zeros((len(inst.models), len(inst.ci)))
    for j in range(len(inst.work)):
        tok[m, inst.release[j]] += inst.work[j]
    choice = np.full(len(inst.work), m)
    return dispatch(inst, tok, "B1 FCFS", choice, time.perf_counter() - t0)


def greedy_carbon(inst: InstanceV3) -> HeuristicResult:
    t0 = time.perf_counter()
    m = _single_model(inst)
    md = inst.models[m]
    best = max(_feasible_points(inst, m), key=lambda p: p.thr_tok_s)
    # capacity at the largest feasible batch, minus the worst-case start-up loss
    slot_cap = (inst.n_gpus // md.gpus) * best.thr_tok_s * 3600 * (inst.dt_h - inst.start_h)
    T = len(inst.ci)
    free = np.full(T, slot_cap)
    tok = np.zeros((len(inst.models), T))
    order = sorted(range(len(inst.work)),
                   key=lambda j: (inst.deadline[j] - inst.release[j], inst.deadline[j]))
    ok = True
    for j in order:  # zero-slack jobs come first, then earliest deadline
        left = inst.work[j]
        window = range(inst.release[j], inst.deadline[j] + 1)
        for t in sorted(window, key=lambda t: inst.ci[t]):
            use = min(left, free[t])
            tok[m, t] += use
            free[t] -= use
            left -= use
            if left <= 1e-9:
                break
        if left > 1e-6:
            ok = False
            tok[m, inst.deadline[j]] += left  # overload; flagged infeasible by dispatch
    res = dispatch(inst, tok, "B2 Greedy-carbon", np.full(len(inst.work), m),
                   time.perf_counter() - t0)
    if not ok:  # overflow was placed at the deadline; dispatch decides if the GPUs suffice
        res.note = (res.note + "; " if res.note else "") + "planning capacity exceeded"
    return res


def _has_solution(sol) -> bool:
    return sol.job_slot is not None and np.isfinite(sol.carbon_kg)


def relax_and_fix(sub: InstanceV3, time_limit: float, gap: float):
    """Fallback when the window MILP finds no incumbent in time.

    1) solve the LP relaxation; 2) give every free job the model with the largest LP z,
    then upgrade free jobs (largest first) to a better model until the cumulative quality
    floor holds; 3) re-solve the MILP with all model choices fixed (only GPU integers left).
    """
    lp = solve_v3(sub, relax=True)
    if lp.status != "Optimal":
        return lp
    q = np.array([md.quality for md in sub.models])
    order_q = np.argsort(q)
    fixed = sub.fixed_choice.copy() if sub.fixed_choice is not None else np.full(len(sub.work), -1)
    free = fixed < 0
    fixed[free] = lp.choice[free]
    w = sub.q_weight if sub.q_weight is not None else sub.work
    fw, fwq = sub.q_fixed

    def floor_ok():
        tot = fw + w[free].sum()
        return tot == 0 or (fwq + (w[free] * q[fixed[free]]).sum()) / tot >= sub.q_min - 1e-9

    for j in sorted(np.flatnonzero(free), key=lambda j: -w[j]):
        if floor_ok():
            break
        better = [m for m in order_q if q[m] > q[fixed[j]]]
        if better:
            fixed[j] = better[-1] if q[better[0]] < sub.q_min else better[0]
    sub2 = InstanceV3(**{**sub.__dict__, "fixed_choice": fixed})
    return solve_v3(sub2, time_limit=time_limit, gap=gap)


def rolling_horizon(inst: InstanceV3, step: int = 24, lookahead: int = 24,
                    time_limit: float = 20, gap: float = 5e-3,
                    reserve: float = 0.3) -> HeuristicResult:
    """`reserve`: share of capacity kept free in the plan beyond the committed slots, so
    that jobs arriving in later windows still fit (avoids myopic backlog)."""
    t_start = time.perf_counter()
    J, M = len(inst.work), len(inst.models)
    T_total = len(inst.ci)
    last_release = int(inst.release.max())
    remaining = inst.work.astype(float).copy()
    choice = np.full(J, -1)
    k_prev = np.zeros(M) if inst.k0 is None else np.asarray(inst.k0, float)
    power = np.zeros(T_total)
    tok = np.zeros((M, T_total))
    starts, feasible, notes = 0.0, True, []
    fallbacks = 0
    q_all = np.array([md.quality for md in inst.models])

    t0 = 0
    while True:
        last = t0 + step > last_release
        active = [j for j in range(J)
                  if remaining[j] > 1e-6 * inst.work[j] and inst.release[j] < t0 + lookahead]
        if not active:
            break
        idx = np.array(active)
        free_j = choice[idx] < 0
        decided = choice >= 0  # jobs whose model is already fixed (all windows so far)
        q_fixed = (float(inst.work[decided].sum()),
                   float((inst.work[decided] * q_all[choice[decided]]).sum()))
        rel = np.maximum(inst.release[idx] - t0, 0)
        dl = inst.deadline[idx] - t0
        horizon = int(dl.max()) + 1
        commit = horizon if last else min(step, horizon)
        frac = np.ones(horizon)
        frac[commit:] = 1.0 - reserve
        sub = InstanceV3(
            remaining[idx], rel, dl, inst.ci[t0:t0 + horizon], inst.models, inst.n_gpus,
            inst.q_min, inst.p_idle_w, inst.start_h, inst.gpu_mem_gb, inst.mem_eta,
            inst.p_cap_w, k_prev, inst.dt_h, fixed_choice=choice[idx],
            q_weight=np.where(free_j, inst.work[idx], 0.0), q_fixed=q_fixed,
            slot_cap_frac=frac)
        sol = solve_v3(sub, time_limit=time_limit, gap=gap)
        if not _has_solution(sol):
            fallbacks += 1
            sol = relax_and_fix(sub, time_limit=time_limit, gap=gap)
        if not _has_solution(sol):
            feasible = False
            notes.append(f"window at t={t0}: {sol.status}")
            break
        served = sol.job_slot[:, :commit].sum(axis=1)
        remaining[idx] -= served
        newly = (served > 0) & (choice[idx] < 0)
        choice[idx[newly]] = sol.choice[newly]
        power[t0:t0 + commit] += sol.power_w[:commit]
        tok[:, t0:t0 + commit] += sol.tokens[:, :commit]
        starts += sol.starts[:, :commit].sum()
        k_prev = sol.warm[:, commit - 1]
        if last:
            break
        t0 += step

    if (remaining > 1e-4 * inst.work).any():
        feasible = False
        notes.append("unfinished work")
    if fallbacks:
        notes.append(f"relax-and-fix used in {fallbacks} window(s)")
    choice[choice < 0] = 0
    carbon = float((inst.ci * power * inst.dt_h).sum() / 1e6)
    q = np.array([md.quality for md in inst.models])
    share = inst.work / inst.work.sum()
    return HeuristicResult(f"M3 Rolling({step}/{lookahead}, r={reserve:g})", feasible, carbon,
                           float(power.sum() * inst.dt_h / 1000), starts, power, tok,
                           float(share @ q[choice]), time.perf_counter() - t_start,
                           "; ".join(notes))
