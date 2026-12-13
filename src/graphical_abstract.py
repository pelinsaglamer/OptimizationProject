"""Graphical abstract: real data -> MILP -> where the CO2 saving comes from.

Writes abstract_graphic/20230808066_graphical_abstract.{pdf,png}. Numbers are read from results/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "abstract_graphic"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, PANEL, EDGE = "#191919", "#666666", "#f5f7fa", "#c9d1db"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=PANEL, ec=EDGE, lw=0.8))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.012), w, 0.012, boxstyle="square,pad=0",
                                fc=color, ec="none"))
    ax.text(x + 0.015, y + h - 0.045, title, fontsize=10.5, weight="bold", color=TEXT, va="top")
    for i, ln in enumerate(lines):
        ax.text(x + 0.015, y + h - 0.115 - i * 0.064, ln, fontsize=8.3, color=TEXT, va="top")


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=14,
                                 color=MUTED, lw=1.4))


def main():
    e2 = pd.read_csv(RES / "e2_slack.csv")
    b1 = e2[(e2.method == "B1 FCFS") & (e2.slack_h == 24)].iloc[0]
    m1 = e2[(e2.method == "M1 MILP") & (e2.slack_h == 24)].iloc[0]
    e6 = pd.read_csv(RES / "e6_seasons.csv")
    total = 100 * (1 - m1.carbon_kg / b1.carbon_kg)
    energy = 100 * (1 - m1.energy_kwh / b1.energy_kwh)
    timing = total - energy  # remaining points from lower average carbon intensity

    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.95, "Carbon-aware scheduling of batch LLM inference on the Turkish grid",
            fontsize=13, weight="bold", color=TEXT, va="top")

    box(ax, 0.02, 0.10, 0.27, 0.72, "Real data", [
        "EPİAŞ: 8,784 h of 2024 generation",
        "    by source → hourly gCO$_2$/kWh",
        "Azure LLM trace: 27.3 M requests",
        "    (1 week, May 2024)",
        "ML.ENERGY: 89 measured (model,",
        "    batch) power/throughput points",
        "Qwen3 8B/14B/32B quality scores",
        "HuggingFace configs → KV memory",
    ], BLUE)
    arrow(ax, 0.30, 0.34, 0.46)
    box(ax, 0.345, 0.10, 0.29, 0.72, "MILP (HiGHS)", [
        "Decide per hour:",
        "  when · which model · batch size",
        "  · how many GPUs on / started",
        "Subject to:",
        "  deadlines · GPU memory (weights",
        "  + KV cache) · power cap ·",
        "  quality floor · start-up losses",
        "≤ 0.4 % from LP bound;",
        "rolling horizon for online use",
    ], AQUA)
    arrow(ax, 0.645, 0.685, 0.46)

    # result panel: stacked horizontal bar of the saving decomposition
    ax.add_patch(FancyBboxPatch((0.69, 0.10), 0.29, 0.72, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=PANEL, ec=EDGE, lw=0.8))
    ax.add_patch(FancyBboxPatch((0.69, 0.808), 0.29, 0.012, boxstyle="square,pad=0", fc=ORANGE, ec="none"))
    ax.text(0.705, 0.775, "Result vs. first-come-first-served", fontsize=10.5, weight="bold",
            color=TEXT, va="top")
    ax.text(0.705, 0.70, f"−{e6.saving_pct.min():.1f} to −{e6.saving_pct.max():.1f} % CO$_2$",
            fontsize=17, weight="bold", color=BLUE, va="top")
    ax.text(0.705, 0.61, "in all five seasons of 2024", fontsize=8.3, color=MUTED, va="top")

    ax.text(0.705, 0.54, f"Saving at 24 h slack ({total:.1f} %) splits into:", fontsize=8.3,
            color=MUTED, va="top")
    bx = fig.add_axes([0.705, 0.33, 0.26, 0.17])
    bx.barh([0], [energy], color=YELLOW, height=0.8, edgecolor="white", lw=2)
    bx.barh([0], [timing], left=[energy], color=BLUE, height=0.8, edgecolor="white", lw=2)
    bx.text(energy / 2, 0, f"energy  {energy:.1f} pts", ha="center", va="center", fontsize=8.3,
            color=TEXT)
    bx.text(energy + timing / 2, 0.48, f"cleaner hours\n{timing:.1f} pts", ha="center",
            va="bottom", fontsize=8.3, color=TEXT)
    bx.set_xlim(0, total * 1.02)
    bx.set_ylim(-0.45, 1.5)
    bx.axis("off")
    ax.text(0.705, 0.30, "Most of it comes from batching work\n"
            "onto fewer GPUs. The daily carbon\n"
            "cycle in Türkiye is fairly flat.", fontsize=8.3, color=TEXT, va="top")

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "20230808066_graphical_abstract.pdf")
    fig.savefig(OUT / "20230808066_graphical_abstract.png", dpi=200)
    print("wrote graphical abstract")


if __name__ == "__main__":
    main()
