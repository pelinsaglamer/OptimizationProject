"""Experiments for Section VI. Each function writes results/<name>.csv.

Usage: python src/experiments.py e1 [e2 ...]
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import pandas as pd

from heuristics import fcfs, greedy_carbon, rolling_horizon
from model_milp import solve_v3
from scenario import build_instance_v3

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MILP_TIME = 300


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


def _hardware():
    import os
    from importlib.metadata import version
    return pd.DataFrame([dict(machine=platform.machine(), processor=platform.processor(),
                              cpu_count=os.cpu_count(), system=platform.platform(),
                              python=platform.python_version(), pulp=version("pulp"),
                              highspy=version("highspy"))])


EXPERIMENTS = {"e1": e1}

if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    _hardware().to_csv(RES / "hardware.csv", index=False)
    for name in sys.argv[1:] or list(EXPERIMENTS):
        EXPERIMENTS[name]()
