"""Experiments for Section VI. Each function writes results/<name>.csv.

Usage: python src/experiments.py e1 [e2 ...]
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import pandas as pd

import numpy as np

from heuristics import fcfs, greedy_carbon, rolling_horizon
from model_milp import InstanceV3, solve_v0, solve_v1, solve_v2, solve_v3
from scenario import build_instance, build_instance_v1, build_instance_v2, build_instance_v3

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MILP_TIME = 300
SWEEP_TIME = 120
BASE = dict(q_min=86.3)            # default quality floor (Qwen3-14B level)
SEASONS = {"winter (Jan 7-13)": -126, "spring (Apr 14-20)": -28, "May 12-18 (trace week)": 0,
           "summer (Jul 14-20)": 63, "autumn (Oct 6-12)": 147}


def _row(case, method, feasible, carbon, energy, q, runtime, gap=None, note=""):
    return dict(case=case, method=method, feasible=feasible, carbon_kg=carbon,
                energy_kwh=energy, avg_quality=q, runtime_s=runtime,
                mip_gap_pct=None if gap is None else 100 * gap, note=note)


def compare_methods(case: str, inst) -> list[dict]:
    rows = []
    for r in (fcfs(inst), greedy_carbon(inst), rolling_horizon(inst, reserve=0.3),
              rolling_horizon(inst, reserve=0.5)):
        rows.append(_row(case, r.name, r.feasible, r.carbon_kg, r.energy_kwh, r.avg_quality,
                         r.runtime_s, note=r.note))
    m1 = solve_v3(inst, time_limit=MILP_TIME)
    rows.append(_row(case, "M1 MILP", m1.status in ("Optimal", "TimeLimit") and
                     m1.carbon_kg == m1.carbon_kg, m1.carbon_kg, m1.energy_kwh,
                     m1.avg_quality, m1.runtime_s, m1.mip_gap, m1.status))
    lb = solve_v3(inst, relax=True)
    rows.append(_row(case, "M2 LP bound", lb.status == "Optimal", lb.carbon_kg, None, None,
                     lb.runtime_s, note="lower bound"))
    return rows


def e1():
    """Main comparison of methods (Table: CO2, energy, quality, runtime)."""
    cases = {
        "Q86.3_S24": dict(slack=24, q_min=86.3),
        "Q84_S24": dict(slack=24, q_min=84.0),
        "Q86.3_S24_cap60": dict(slack=24, q_min=86.3, p_cap_frac=0.6),
    }
    rows = []
    for case, kw in cases.items():
        rows += compare_methods(case, build_instance_v3(**kw))
        pd.DataFrame(rows).to_csv(RES / "e1_methods.csv", index=False)  # save progress
        print(pd.DataFrame(rows).tail(5).to_string(index=False), flush=True)
    return pd.DataFrame(rows)


def _m1(inst, **kw):
    sol = solve_v3(inst, time_limit=kw.pop("time_limit", SWEEP_TIME), **kw)
    return sol


def _save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}.csv", index=False)
    return df


def e2():
    """Slack sweep: CO2 of B1, B2, M1; split into energy and average carbon intensity."""
    rows = []
    for S in [0, 2, 6, 12, 24, 48, 72]:
        inst = build_instance_v3(slack=S, **BASE)
        for name, r in (("B1 FCFS", fcfs(inst)), ("B2 Greedy-carbon", greedy_carbon(inst))):
            rows.append(dict(slack_h=S, method=name, feasible=r.feasible, carbon_kg=r.carbon_kg,
                             energy_kwh=r.energy_kwh, runtime_s=r.runtime_s, mip_gap_pct=None))
        m = _m1(inst)
        rows.append(dict(slack_h=S, method="M1 MILP", feasible=m.status in ("Optimal", "TimeLimit"),
                         carbon_kg=m.carbon_kg, energy_kwh=m.energy_kwh, runtime_s=m.runtime_s,
                         mip_gap_pct=None if m.mip_gap is None else 100 * m.mip_gap))
        print(pd.DataFrame(rows[-3:]).to_string(index=False), flush=True)
        _save(rows, "e2_slack")
    df = _save(rows, "e2_slack")
    df["g_per_kwh"] = 1000 * df.carbon_kg / df.energy_kwh
    return _save(df.to_dict("records"), "e2_slack")


def e3():
    """Carbon-quality Pareto front for slack 0 and 24 h."""
    rows = []
    for S in [0, 24]:
        for q in [79.6, 81.0, 82.5, 84.0, 85.0, 86.3, 87.5, 89.0, 90.0, 91.0]:
            m = _m1(build_instance_v3(slack=S, q_min=q))
            mix = {k[0].split("-")[-1]: 0.0 for k in m.batch_mix}
            tot = m.tokens.sum()
            for i, md in enumerate(build_instance_v3(slack=0, q_min=q).models):
                mix[md.name.split("-")[-1]] = float(m.tokens[i].sum() / tot) if tot else np.nan
            rows.append(dict(slack_h=S, q_min=q, status=m.status, carbon_kg=m.carbon_kg,
                             energy_kwh=m.energy_kwh, avg_quality=m.avg_quality,
                             mip_gap_pct=None if m.mip_gap is None else 100 * m.mip_gap,
                             runtime_s=m.runtime_s, **{f"share_{k}": v for k, v in mix.items()}))
            print(rows[-1], flush=True)
            _save(rows, "e3_pareto")
    return _save(rows, "e3_pareto")


def e4():
    """Scalability: cluster size (demand scales with it). M1 vs M3 runtime and gap."""
    rows = []
    for N in [8, 16, 32, 64]:
        inst = build_instance_v3(slack=24, q_min=84.0, n_gpus=N)
        lb = solve_v3(inst, relax=True)
        m = solve_v3(inst, time_limit=MILP_TIME)
        r = rolling_horizon(inst, reserve=0.3)
        for name, c, t, g, feas in (
                ("M1 MILP", m.carbon_kg, m.runtime_s, m.mip_gap, m.status),
                (r.name, r.carbon_kg, r.runtime_s, None, r.feasible)):
            rows.append(dict(n_gpus=N, method=name, carbon_kg=c, runtime_s=t, status=feas,
                             mip_gap_pct=None if g is None else 100 * g,
                             gap_to_lp_pct=100 * (c - lb.carbon_kg) / c if c == c else None,
                             lp_bound_kg=lb.carbon_kg, n_jobs=len(inst.work)))
        print(pd.DataFrame(rows[-2:]).to_string(index=False), flush=True)
        _save(rows, "e4_scalability")
    return _save(rows, "e4_scalability")


def _realized(sol, ci_true, dt=1.0):
    return float((ci_true * sol.power_w * dt).sum() / 1e6)


def e5():
    """Carbon-forecast error: plan with a forecast, pay with the true CI."""
    rows = []
    base = build_instance_v3(slack=24, **BASE)
    perfect = _m1(base)
    rows.append(dict(forecast="perfect", sigma=0.0, seed=None, planned_kg=perfect.carbon_kg,
                     realized_kg=perfect.carbon_kg))
    # persistence forecast: same hour of the previous day (real data, shifted 24 h)
    prev = build_instance_v3(slack=24, ci_offset_days=-1, **BASE).ci
    sol = _m1(InstanceV3(**{**base.__dict__, "ci": prev}))
    rows.append(dict(forecast="persistence (t-24h)", sigma=None, seed=None,
                     planned_kg=sol.carbon_kg, realized_kg=_realized(sol, base.ci)))
    print(rows[-1], flush=True)
    rng = np.random.default_rng(42)
    for sigma in [0.05, 0.1, 0.2, 0.3]:
        for seed in range(5):
            noisy = base.ci * np.exp(rng.normal(0, sigma, size=len(base.ci)))
            sol = _m1(InstanceV3(**{**base.__dict__, "ci": noisy}))
            rows.append(dict(forecast="lognormal noise", sigma=sigma, seed=seed,
                             planned_kg=sol.carbon_kg, realized_kg=_realized(sol, base.ci)))
            print(rows[-1], flush=True)
            _save(rows, "e5_forecast")
    b1 = fcfs(base)
    rows.append(dict(forecast="B1 FCFS (no forecast needed)", sigma=None, seed=None,
                     planned_kg=b1.carbon_kg, realized_kg=b1.carbon_kg))
    return _save(rows, "e5_forecast")


def e6():
    """Seasons: same workload week, grid carbon intensity of five weeks of 2024."""
    rows = []
    for season, off in SEASONS.items():
        inst = build_instance_v3(slack=24, ci_offset_days=off, **BASE)
        b1, m = fcfs(inst), _m1(inst)
        rows.append(dict(season=season, ci_mean=float(inst.ci.mean()), ci_min=float(inst.ci.min()),
                         ci_max=float(inst.ci.max()), b1_kg=b1.carbon_kg, m1_kg=m.carbon_kg,
                         b1_kwh=b1.energy_kwh, m1_kwh=m.energy_kwh,
                         saving_pct=100 * (1 - m.carbon_kg / b1.carbon_kg),
                         energy_saving_pct=100 * (1 - m.energy_kwh / b1.energy_kwh)))
        print(rows[-1], flush=True)
        _save(rows, "e6_seasons")
    return _save(rows, "e6_seasons")


def e7():
    """Ablation v0 -> v3: how each modelling layer changes the estimated benefit of slack."""
    rows = []
    for ver in ["v0", "v1", "v2", "v3"]:
        res = {}
        for S in [0, 24]:
            if ver == "v0":
                sol = solve_v0(build_instance(slack=S), time_limit=SWEEP_TIME)
            elif ver == "v1":
                sol = solve_v1(build_instance_v1(S, 86.3), time_limit=SWEEP_TIME)
            elif ver == "v2":
                sol = solve_v2(build_instance_v2(S, 86.3), time_limit=SWEEP_TIME)
            else:
                sol = _m1(build_instance_v3(slack=S, **BASE))
            res[S] = sol
        rows.append(dict(version=ver, co2_s0_kg=res[0].carbon_kg, co2_s24_kg=res[24].carbon_kg,
                         kwh_s0=res[0].energy_kwh, kwh_s24=res[24].energy_kwh,
                         saving_pct=100 * (1 - res[24].carbon_kg / res[0].carbon_kg),
                         energy_saving_pct=100 * (1 - res[24].energy_kwh / res[0].energy_kwh)))
        print(rows[-1], flush=True)
        _save(rows, "e7_ablation")
    return _save(rows, "e7_ablation")


def sens():
    """One-at-a-time sensitivity of the slack benefit (M1, S=24 vs S=0) and vs B1."""
    params = {
        "start_h": [5 / 60, 15 / 60, 30 / 60],
        "p_idle_w": [0.0, 70.0, 150.0],
        "seq_len": [760, 1738],
        "beta": [0.25, 0.5, 0.75],
        "utilization": [0.3, 0.5, 0.7],
    }
    rows = []
    for p, values in params.items():
        for v in values:
            kw = {**BASE, p: v}
            i0, i24 = build_instance_v3(slack=0, **kw), build_instance_v3(slack=24, **kw)
            s0, s24, b1 = _m1(i0), _m1(i24), fcfs(i24)
            rows.append(dict(param=p, value=v, m1_s0_kg=s0.carbon_kg, m1_s24_kg=s24.carbon_kg,
                             b1_kg=b1.carbon_kg,
                             slack_saving_pct=100 * (1 - s24.carbon_kg / s0.carbon_kg),
                             vs_b1_saving_pct=100 * (1 - s24.carbon_kg / b1.carbon_kg),
                             gap_s24_pct=None if s24.mip_gap is None else 100 * s24.mip_gap))
            print(rows[-1], flush=True)
            _save(rows, "sensitivity")
    return _save(rows, "sensitivity")


def _hardware():
    import os
    from importlib.metadata import version
    return pd.DataFrame([dict(machine=platform.machine(), processor=platform.processor(),
                              cpu_count=os.cpu_count(), system=platform.platform(),
                              python=platform.python_version(), pulp=version("pulp"),
                              highspy=version("highspy"))])


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7,
               "sens": sens}

if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    _hardware().to_csv(RES / "hardware.csv", index=False)
    for name in sys.argv[1:] or list(EXPERIMENTS):
        EXPERIMENTS[name]()
