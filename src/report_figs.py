"""Draw the README figures from results/*.json. Writes docs/images/*.png."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TARGETS  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")
BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b", "#52514e"
NAMES = ["Methane\n(t_ch4)", "NO2\n(t_no2)", "CO\n(t_co)", "Aerosol\n(t_aai)", "Fire/flare\n(t_firms)"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def read_json(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


STARTER = [read_json("leaderboard.json")["official_starter"]["rmse"][t] for t in TARGETS]
FINAL = [read_json("cv_results.json")["v5"]["rmse"][t] for t in TARGETS]
FLOOR = [read_json("oracle.json")[t]["floor"] for t in TARGETS]


def bars(ax, groups, series, colors, labels):
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, vals, w - 0.02, color=c, label=lab, zorder=2)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.axhline(1.0, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(
        len(groups) - 0.45, 1.075, "dashed line: predict zero = 1.0", ha="right", va="bottom", fontsize=7, color=INK2
    )
    ax.grid(axis="y", color="#e4e3df", lw=0.6, zorder=0)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, ncol=len(series), loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=8)


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bars(ax, NAMES, [STARTER, FINAL], [GREY, BLUE], ["Official starter baseline", "Final blend (v5)"])
    ax.set_ylabel("site-grouped CV RMSE (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_targets.png"))


def fig2():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bars(ax, NAMES, [FINAL, FLOOR], [BLUE, ORANGE], ["Final blend", "Oracle floor (perfect site means)"])
    ax.set_ylabel("RMSE")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_floor.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig1()
    fig2()
