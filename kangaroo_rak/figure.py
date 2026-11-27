"""Fig. 6: the RAK model on two robots (a), and three energy-efficiency panels still to come (b-d).

a: the same RAK experiment on TIAGo's 7-DoF arm in Gazebo (the paper's run, read from
``results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json``) and on both 4-DoF arms of PAL's Kangaroo in
MuJoCo: final hand-to-goal distance of every reach (dots), median with capped interquartile whiskers, each robot's
success limit (5% of its arm's reach, dotted) and targets reached (numbers on top). TIAGo's 7 joints are asked for the
full pose, Kangaroo's 4 for the position. A run not finished yet is drawn as "not run yet". Panels b-d are framed and
labelled, to be filled later.

Writes ``kangaroo_rak/figures/fig6_kangaroo.{pdf,svg,png}`` and the panel data ``fig6a_reaches.csv``.
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .run import collect  # noqa: E402

FIGURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
WIDTH = 178 / 25.4
TIAGO_RUN = os.path.join(os.path.dirname(FIGURES), "..", "results", "ring_attractor_kinematics", "reach_gazebo", "tiago7_seed1.json")
#: (label, chain, colour) of each robot
ROBOTS = [("TIAGo 7-DoF\n(Gazebo)", "tiago7", "#3A3F44"), ("Kangaroo left\n(MuJoCo)", "kangaroo_left4", "#B35806"),
          ("Kangaroo right\n(MuJoCo)", "kangaroo_right4", "#B35806")]
TOL_FRAC = 0.05
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "kangaroo-rak",
})


def panel(ax, letter, title, x=-.15):
    ax.text(x, 1.11, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
    ax.set_title(title, loc="left", pad=9)


def main() -> None:
    from reaching_benchmark.geometry.chains import get_chain, workspace
    os.makedirs(FIGURES, exist_ok=True)
    fig = plt.figure(figsize=(WIDTH, 120 / 25.4))
    gs = fig.add_gridspec(2, 2, left=.09, right=.975, bottom=.09, top=.9, hspace=.6, wspace=.32)
    ax = fig.add_subplot(gs[0, 0])
    rows_out = []
    for j, (label, chain_name, colour) in enumerate(ROBOTS):
        if chain_name == "tiago7":
            with open(TIAGO_RUN, encoding="utf-8") as stream:
                rows = json.load(stream)["rows"]
        else:
            rows = collect("mujoco", chain_name[len("kangaroo_"):-1])
        radius_mm = 1000.0 * workspace(get_chain(chain_name)).radius
        tol = TOL_FRAC * radius_mm
        ax.plot([j - .4, j + .4], [tol, tol], color="#59646A", lw=.8, ls=":", zorder=1)
        if rows is None:
            ax.text(j, 2, "not run yet", ha="center", va="bottom", rotation=90, fontsize=5.2, color="#59646A")
            continue
        v = np.array([r["final_error_reach"] * radius_mm for r in rows])
        jitter = np.random.default_rng(j).uniform(-.22, .22, len(v))
        ax.scatter(j + jitter, np.clip(v, 1.05, 950), s=5, color=colour, alpha=.5, linewidths=0, zorder=2)
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax.errorbar(j, q50, yerr=[[q50 - q25], [q75 - q50]], fmt="o", color="#222222", elinewidth=.9, capsize=3, capthick=.9,
                    markersize=3.6, markerfacecolor="white", markeredgewidth=1.0, zorder=4)
        ax.text(j, 1.02, "%d" % sum(bool(r["reached"]) for r in rows), ha="center", va="bottom", fontsize=5.8, color=colour,
                fontweight="bold", transform=ax.get_xaxis_transform())
        rows_out += [[chain_name, r["index"], r["final_error_reach"] * radius_mm, int(bool(r["reached"]))] for r in rows]
    ax.set(yscale="log", ylim=(1, 1000), xlim=(-.6, len(ROBOTS) - .4), xticks=range(len(ROBOTS)),
           ylabel="Final position error (mm)")
    ax.set_xticklabels([label for label, _, _ in ROBOTS], fontsize=5.8)
    for t, (_, _, colour) in zip(ax.get_xticklabels(), ROBOTS):
        t.set_color(colour)
    ax.tick_params(axis="x", length=0)
    panel(ax, "a", "RAK model on two robots (numbers: targets reached of 30)", x=-.2)
    for letter, (r, c) in zip("bcd", ((0, 1), (1, 0), (1, 1))):
        ax = fig.add_subplot(gs[r, c])
        ax.set(xticks=[], yticks=[])
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
        for spine in ax.spines.values():
            spine.set_color("#C8CDD0")
        ax.text(.5, .5, "Energy efficiency\n(to come)", transform=ax.transAxes, ha="center", va="center", fontsize=7,
                color="#8A9296")
        panel(ax, letter, "Energy efficiency", x=-.08)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(FIGURES, "fig6_kangaroo." + ext), dpi=300, facecolor="white",
                    metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(ext, {}))
    plt.close(fig)
    with open(os.path.join(FIGURES, "fig6a_reaches.csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "target_index", "final_position_error_mm", "reached"])
        writer.writerows(rows_out)
    print("Fig. 6 written to", FIGURES)
