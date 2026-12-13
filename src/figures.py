"""Figures for the paper (IEEE single column = 3.5 in). Reads results/*.csv, writes figures/.

Usage: python src/figures.py [f1 f2 ...]   (default: all whose inputs exist)

Colours: reference categorical palette (validated, adjacent pairs) in fixed order.
Every series also gets its own marker / line style so the figures survive grayscale print.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, PROC = ROOT / "results", ROOT / "figures", ROOT / "data" / "processed"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_STYLE = {  # fixed: colour follows the method, never its rank
    "B1 FCFS": dict(color=ORANGE, marker="s", ls="--"),
    "B2 Greedy-carbon": dict(color=YELLOW, marker="^", ls=":"),
    "M3 Rolling": dict(color=AQUA, marker="D", ls="-."),
    "M1 MILP": dict(color=BLUE, marker="o", ls="-"),
}
COL_W = 3.5

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "lines.markersize": 4, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def f1_carbon():
    """Grid carbon intensity: trace week (top) and mean daily profile by season (bottom)."""
    sys.path.insert(0, str(ROOT / "src"))
    from scenario import load_inputs
    wl, ci, _ = load_inputs()
    start = wl.index[0]
    week = ci.loc[start: start + pd.Timedelta(hours=167)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 3.3), gridspec_kw={"hspace": 0.55})
    a.plot(np.arange(len(week)), week.values, color=BLUE)
    a.set_xticks(range(0, 169, 24), [d.strftime("%a") for d in
                                     pd.date_range(start, periods=8, freq="D")])
    a.set_ylabel("gCO$_2$/kWh")
    a.set_title("(a) Hourly carbon intensity, 12–18 May 2024", loc="left")
    seasons = {"Jan": [1], "Apr": [4], "Jul": [7], "Oct": [10]}
    styles = [(BLUE, "-"), (ORANGE, "--"), (AQUA, "-."), (YELLOW, ":")]
    for (lab, months), (c, ls) in zip(seasons.items(), styles):
        prof = ci[ci.index.month.isin(months)].groupby(ci[ci.index.month.isin(months)].index.hour).mean()
        b.plot(prof.index, prof.values, color=c, ls=ls)
        b.annotate(lab, (23, prof.values[-1]), xytext=(3, 0), textcoords="offset points",
                   va="center", fontsize=7, color=TEXT)
    b.set_xlim(0, 25.5)
    b.set_xticks(range(0, 24, 6))
    b.set_xlabel("Hour of day (local time)")
    b.set_ylabel("gCO$_2$/kWh")
    b.set_title("(b) Mean daily profile by month, 2024", loc="left")
    _save(fig, "f1_carbon_intensity")


def f2_slack():
    d = pd.read_csv(RES / "e2_slack.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2), gridspec_kw={"wspace": 0.3})
    for m, g in d.groupby("method"):
        st = METHOD_STYLE[m]
        a.plot(g.slack_h, g.carbon_kg, label=m, **st)
        b.plot(g.slack_h, g.energy_kwh, label=m, **st)
    a.set_xlabel("Deadline slack (h)")
    a.set_ylabel("CO$_2$ per week (kg)")
    a.set_title("(a) Emissions", loc="left")
    b.set_xlabel("Deadline slack (h)")
    b.set_ylabel("Energy per week (kWh)")
    b.set_title("(b) Energy", loc="left")
    a.legend(loc="center right")
    _save(fig, "f2_slack")


def f3_pareto():
    d = pd.read_csv(RES / "e3_pareto.csv")
    d = d[np.isfinite(d.carbon_kg)]
    fig, a = plt.subplots(figsize=(COL_W, 2.3))
    for S, st in ((0, dict(color=ORANGE, marker="s", ls="--")), (24, dict(color=BLUE, marker="o", ls="-"))):
        g = d[d.slack_h == S].sort_values("q_min")
        a.plot(g.avg_quality, g.carbon_kg, label=f"slack {S} h", **st)
    a.set_xlabel("Token-weighted Arena-Hard score (quality floor)")
    a.set_ylabel("CO$_2$ per week (kg)")
    a.legend(loc="upper left")
    _save(fig, "f3_pareto")


def f4_scalability():
    d = pd.read_csv(RES / "e4_scalability.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2), gridspec_kw={"wspace": 0.3})
    for m, g in d.groupby("method"):
        st = METHOD_STYLE["M1 MILP" if m.startswith("M1") else "M3 Rolling"]
        lab = "M1 MILP" if m.startswith("M1") else "M3 Rolling horizon"
        a.plot(g.n_gpus, g.runtime_s, label=lab, **st)
        b.plot(g.n_gpus, g.gap_to_lp_pct, label=lab, **st)
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
        ax.set_xlabel("GPUs in cluster")
    a.set_yscale("log")
    a.set_yticks([10, 20, 50, 100, 200, 300], ["10", "20", "50", "100", "200", "300"])
    a.minorticks_off()
    a.set_ylabel("Solve time (s)")
    a.set_title("(a) Runtime", loc="left")
    b.set_ylabel("Gap to LP bound (%)")
    b.set_title("(b) Solution quality", loc="left")
    a.annotate("300 s time limit", (11.3, 300), xytext=(0, -5), textcoords="offset points",
               ha="center", va="top", fontsize=7, color=MUTED)
    a.legend(loc="lower left")
    _save(fig, "f4_scalability")


def f5_forecast():
    d = pd.read_csv(RES / "e5_forecast.csv")
    perfect = d[d.forecast == "perfect"].realized_kg.iloc[0]
    b1 = d[d.forecast.str.startswith("B1")].realized_kg.iloc[0]
    pers = d[d.forecast.str.startswith("persistence")].realized_kg.iloc[0]
    noise = d[d.forecast == "lognormal noise"]
    fig, a = plt.subplots(figsize=(COL_W, 2.3))
    sig = sorted(noise.sigma.unique())
    for i, s in enumerate(sig):
        v = noise[noise.sigma == s].realized_kg
        a.scatter(np.full(len(v), i), v, color=BLUE, s=12, zorder=3, edgecolor="white", lw=0.5)
        a.plot([i - 0.2, i + 0.2], [v.mean()] * 2, color=TEXT, lw=1)
    a.axhline(perfect, color=BLUE, ls="-", lw=1)
    a.axhline(pers, color=AQUA, ls="-.", lw=1)
    a.axhline(b1, color=ORANGE, ls="--", lw=1)
    for y, lab, dy, va in ((perfect, "perfect forecast", -2, "top"),
                           (pers, "persistence (t−24 h)", 2, "bottom"),
                           (b1, "B1 FCFS", -2, "top")):
        a.annotate(lab, (len(sig) - 0.55, y), xytext=(0, dy), textcoords="offset points",
                   ha="right", va=va, fontsize=7, color=TEXT)
    a.set_xticks(range(len(sig)), [f"σ = {s:g}" for s in sig])
    a.set_xlim(-0.5, len(sig) - 0.5)
    a.set_ylim(perfect - 1.8, b1 + 1.0)
    a.set_ylabel("Realized CO$_2$ per week (kg)")
    a.set_xlabel("Forecast noise (log-normal)")
    _save(fig, "f5_forecast")


def f6_seasons():
    d = pd.read_csv(RES / "e6_seasons.csv")
    fig, a = plt.subplots(figsize=(COL_W, 2.2))
    x = np.arange(len(d))
    w = 0.38
    a.bar(x - w / 2 - 0.01, d.energy_saving_pct, w, color=YELLOW, label="energy")
    a.bar(x + w / 2 + 0.01, d.saving_pct, w, color=BLUE, label="CO$_2$")
    a.set_xticks(x, [s.split(" (")[0] for s in d.season], rotation=0)
    a.set_ylabel("Saving vs. B1 FCFS (%)")
    a.set_ylim(0, max(d.saving_pct.max(), d.energy_saving_pct.max()) * 1.3)
    a.legend(loc="upper left", ncols=2)
    _save(fig, "f6_seasons")


def f7_schedule():
    """Cluster power over the week: B1 vs M1 (S = 24 h), with carbon intensity below."""
    sys.path.insert(0, str(ROOT / "src"))
    from heuristics import fcfs
    from model_milp import solve_v3
    from scenario import build_instance_v3
    inst = build_instance_v3(slack=24, q_min=86.3)
    b1, m1 = fcfs(inst), solve_v3(inst, time_limit=120)
    T = 168 + 24
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W * 2, 2.8), sharex=True,
                               gridspec_kw={"hspace": 0.15, "height_ratios": [2, 1]})
    a.step(range(T), b1.power_w[:T] / 1000, where="post", label="B1 FCFS", color=ORANGE, ls="--", lw=1)
    a.step(range(T), m1.power_w[:T] / 1000, where="post", label="M1 MILP", color=BLUE, lw=1.2)
    a.set_ylabel("Cluster power (kW)")
    a.set_ylim(0, 6.2)
    a.legend(loc="upper right", ncols=2)
    b.plot(range(T), inst.ci[:T], color=MUTED, lw=1)
    b.set_ylabel("gCO$_2$/kWh")
    b.set_xlabel("Hour of week (from Sun 12 May 2024, 00:00 local)")
    b.set_xticks(range(0, T + 1, 24))
    _save(fig, "f7_schedule")


FIGS = {"f1": (f1_carbon, None), "f2": (f2_slack, "e2_slack.csv"),
        "f3": (f3_pareto, "e3_pareto.csv"), "f4": (f4_scalability, "e4_scalability.csv"),
        "f5": (f5_forecast, "e5_forecast.csv"), "f6": (f6_seasons, "e6_seasons.csv"),
        "f7": (f7_schedule, None)}

if __name__ == "__main__":
    for k in sys.argv[1:] or list(FIGS):
        fn, need = FIGS[k]
        if need and not (RES / need).exists():
            print("skip", k, "(missing", need + ")")
            continue
        fn()
