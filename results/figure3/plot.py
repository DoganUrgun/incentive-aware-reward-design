"""Render Figure 3 with the three accompanying figure3_*.csv files.

Run python plot.py to write results_overview.pdf, or python plot.py --preview
to write a PNG instead. Requires Matplotlib, NumPy and pandas.
The asterisk identifies the adjusted module condition in panel (b) only.
"""

import argparse
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7.4,
        "text.color": "#17293A",
        "axes.labelcolor": "#17293A",
        "xtick.color": "#17293A",
        "ytick.color": "#17293A",
        "axes.edgecolor": "#718392",
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "pdf.compression": 9,
        "axes.linewidth": 0.45,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
    }
)

if "Arial" not in {f.name for f in font_manager.fontManager.ttflist}:
    mpl.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
W = 394
INK = "#192E42"


def figure(h):
    fig = plt.figure(figsize=(W / 72, h / 72), dpi=144, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(h, 0), frameon=False)
    ax.set_axis_off()
    return fig, ax


def line(ax, xy, color=INK, lw=0.82, dash="-", z=4):
    ax.plot(*zip(*xy), color=color, lw=lw, ls=dash, solid_capstyle="butt", zorder=z)


def label(ax, x, y, t, sz=7.5, bold=False, color=INK, align="left", **kwargs):
    return ax.text(
        x,
        y,
        t,
        fontsize=sz,
        ha=align,
        va="center",
        fontweight="bold" if bold else "normal",
        color=color,
        zorder=10,
        **kwargs,
    )


T = ("Forced Coordination", "Asymmetric Advantages", "Level-Based Foraging")
C = ("Task only", "Manual", "Eureka pattern", "Agent without module", "Agent with module")
FIRST, SECOND = 409600, 819200
COLORS = ["#5F6770", "#CD7417", "#9261A2", "#235EA1", "#008363"]
DASHES = [(0, (1.15, 1.55)), (0, (5, 1.3, 1.2, 1.3)), (0, (2.5, 1.1)), (0, (5, 1.8)), "-"]
GRID = "#D4DBE1"

LINEAR = [1.05, 1.04, 1.08, 1.16, 1.33]
MS = ["o"] * 5


def read(file):
    f = pd.read_csv(HERE / ("figure3_" + file + ".csv"))
    assert (f["seeds_per_program"] == 10).all()
    assert (f["episodes_per_policy"] == (5 if file == "curves" else 30)).all()
    assert (f.sd >= 0).all()
    adjusted = f.condition == "Agent with module + fixed credit rules"
    aa = f.task == T[1]
    assert adjusted.sum() == {"curves": 21, "endpoints": 2, "recipe_events": 0}[file]
    assert aa[adjusted].all() and not (aa & (f.condition == C[-1])).any()
    f.loc[adjusted, "condition"] = C[-1]
    assert f.condition.isin(C).all()
    is_fixed = f.condition.isin(C[:2])
    assert (f.programs == np.where(is_fixed, 1, 3)).all()
    assert (f.sd_across == np.where(is_fixed, "policy seeds", "search means")).all()
    return f


curves = read("curves").query("quantity=='task return'")
endpoints = read("endpoints").query("quantity=='task return'")
events = read("recipe_events")
assert len(events) == 24 and len(curves) == 315 and len(endpoints) == 30
assert (events.budget == "B").all() and (events.task == T[0]).all()
assert (curves.transitions == curves["update"] * 2048).all()
assert (endpoints.transitions == np.where(endpoints.budget == "B", FIRST, SECOND)).all()
assert (curves["mean"] >= 0).all()


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_zorder(1.1)
    ax.tick_params(labelsize=7.0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.48, zorder=0)
    ax.set_facecolor("none")


def series(ax, j):
    t = T[j]
    style(ax)
    ax.set_xlim(-0.006, 0.848)
    ticks = [[0, 50, 100, 150, 200], [0, 100, 200, 300, 400], [0, 0.25, 0.5, 0.75, 1.0]][j]
    y0, y1 = [(-6, 205), (-47, 475), (-0.05, 1.14)][j]
    ax.set_ylim(y0, y1)
    ax.set_yticks(ticks)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], labels=["0", "0.2", "0.4", "0.6", "0.8"])
    if j == 2:
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    for x, s in [(FIRST, "B"), (SECOND, "2B")]:
        ax.axvline(x / 1e6, color="#7B8E9D", lw=0.70, ls=(0, (2, 1.8)), zorder=1.85)
        ax.text(
            x / 1e6,
            1.025,
            s,
            ha="center",
            va="bottom",
            transform=ax.get_xaxis_transform(),
            fontstyle="italic",
            fontsize=7.0,
            color=INK,
        )
    for i, c in enumerate(C):
        d = curves[(curves.task == t) & (curves.condition == c)].sort_values("transitions")
        e = endpoints[(endpoints.task == t) & (endpoints.condition == c)].sort_values(
            "transitions"
        )
        assert list(d["update"]) == list(range(1, 400, 20)) + [400]
        assert list(e.budget) == ["B", "2B"]
        x = d.transitions.to_numpy() / 1e6
        y = d["mean"].to_numpy()
        sd = d.sd.to_numpy()
        assert y0 <= (y - sd).min() and y1 >= (y + sd).max()
        ax.fill_between(
            x,
            y - sd,
            y + sd,
            fc=COLORS[i],
            alpha=[0.09, 0.11, 0.12, 0.13, 0.15][i],
            lw=0,
            zorder=1.3 + 0.09 * i,
        )
        ax.plot(x, y, c=COLORS[i], ls=DASHES[i], lw=LINEAR[i], zorder=2 + 0.1 * i)
        ax.plot(
            e.transitions / 1e6,
            e["mean"],
            ls="none",
            mfc=COLORS[i],
            mec="white",
            marker=MS[i],
            ms=3.55,
            mew=0.58,
            zorder=3 + 0.1 * i,
        )


def eventbars(ax, k):
    style(ax)
    family = ["valid", "invalid"][k]
    categories = ["cooking_starts", "soup_pickups", "deliveries"]
    pos = np.array([0, 1, 2])
    ax.set_xlim(-0.51, 2.51)
    ax.set_xticks(pos, labels=["Cooking start", "Soup pickup", "Delivery"])
    ax.tick_params(axis="x", length=0, pad=3.1)
    ax.set_ylim(0, [6.45, 3.10][k])
    ax.set_yticks([[0, 2, 4, 6], [0, 1, 2, 3]][k])
    for i, c in enumerate(C[1:], start=1):
        d = events[events.condition == c].set_index("quantity")
        rows = d.loc[[family + "_" + kind for kind in categories]]
        assert len(rows) == 3
        yy = rows["mean"].to_numpy()
        sd = rows.sd.to_numpy()
        x = pos + (i - 2.5) * 0.187
        ax.bar(x, yy, width=0.167, fc=COLORS[i], edgecolor="none", lw=0, zorder=2)
        ax.errorbar(
            x,
            yy,
            yerr=sd,
            fmt="none",
            ecolor="#263441",
            elinewidth=0.65,
            capsize=1.9,
            capthick=0.67,
            zorder=3,
        )
        if k == 0:
            ref = endpoints[
                (endpoints.condition == c)
                & (endpoints.task == T[0])
                & (endpoints.budget == "B")
            ].iloc[0]
            assert np.isclose(ref["mean"], yy[2] * 20, atol=0.0001)
            assert np.isclose(ref.sd, sd[2] * 20, atol=0.0001)


def legend(ax):
    pos = [5, 65, 123, 196, 296]
    for i, (x, c) in enumerate(zip(pos, C)):
        line(ax, [(x, 6.3), (x + 13.6, 6.3)], COLORS[i], LINEAR[i], DASHES[i], z=3)
        ax.plot(
            x + 6.8,
            6.3,
            marker=MS[i],
            ms=3.6,
            mec="white",
            mew=0.5,
            mfc=COLORS[i],
            ls="none",
            zorder=7,
        )
        label(ax, x + 16.7, 6.3, c + ("*" if i == 4 else ""), 7.6, False, INK, "left")


def charts():
    H = 261
    fig, ax = figure(H)

    def panel(x, y, w, h):
        return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])

    legend(ax)
    line(ax, [(0, 14), (W, 14)], GRID, 0.55)
    for j, x in enumerate([26, 153, 283]):
        label(ax, x + 53.5, 23.8, f"({'abc'[j]}) {T[j]}", 8.0, True, INK, "center")
        series(panel(x, 42, 106, 84), j)
    label(ax, 4.8, 84, "Task return", 7.55, False, INK, "center", rotation=90)
    label(ax, W / 2, 146.5, "Training transitions (millions)", 7.55, False, INK, "center")
    for k, x in enumerate([26, 218]):
        label(
            ax,
            x + 85,
            164.2,
            ["(d) Valid recipe events at $B$", "(e) Invalid recipe events at $B$"][k],
            8.15,
            True,
            INK,
            "center",
        )
        eventbars(panel(x, 174, 171, 74), k)
    label(ax, 4.8, 211, "Events per episode", 7.55, False, INK, "center", rotation=90)

    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 3.")
    parser.add_argument("--preview", action="store_true", help="Save PNG instead of PDF.")
    options = parser.parse_args()
    fig = charts()
    if options.preview:
        fig.savefig(HERE / "results_overview.png", dpi=216)
    else:
        fig.savefig(
            HERE / "results_overview.pdf",
            metadata={"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None},
        )
    plt.close(fig)
