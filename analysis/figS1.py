"""Supplementary Fig. S1: reaching in detail (extends Fig. 3 alt), in the style of the alternate main figures.

a  how one reach is scored (RAK in Gazebo, target 0, the reach of Figs. 1 and 3): the hand's position and orientation
   error, each over its tolerance (40.3 mm, 5 degrees), against time. Marked: the encoded goal arriving at the goal
   (the session's travel rules: 1 rad/s per angle, 0.3 reach/s), the hand coming within tolerance and staying there,
   and the last 2 s with the hand still, after which the trial ends. The final sample decides whether it is reached
b  RAK on the kinematic arm, the first 20 of the 30 targets (kernel seed 1), undisturbed, with a 0.3 rad push of one
   joint at 2 s, or with a noise current (100 pA s.d.) into the pose-computation populations throughout: median pose
   error over tolerance (the larger of the two ratios; below 1, both within tolerance); after a trial ends it keeps
   its final error
c  RAK on the kinematic arm (Supplementary Table S3 before): every arm and kernel seed on the 30 targets, and the
   reaches of b; the columns of Fig. 3 alt d (time to reach: missed targets at 25 s)
d  predictive encoding, paired by target (Supplementary Table S4 before): with minus without, median and bootstrap
   95% interval, per plant, control gain and kernel seed

``python3 -B -m analysis figure figS1`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host) prints it.
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

from benchmark.geometry.chains import get_chain, workspace
from benchmark.statistics import censored, paired, success_summary

from .alt_style import GOAL, GOAL_FILL, GREY, INK, MODEL, NOTE_PT, PALE, STATE, TICK_PT, Page, style
from .fig3_alt import GRID, course
from .figures import (LIMIT_S, ONSET_S, RADIUS_MM, TOL_DEG, TOL_MM, csvout, goal_arrival_s, matched, rows)

NAME = "figS1_reaching"
WIDTH_MM, HEIGHT_MM = 178, 160
RAK = MODEL["rak"][1]
ARRIVAL = dict(color=GREY, lw=.8, ls=(0, (4, 1.6)))
INSIDE = dict(color=STATE, lw=.8, ls=(0, (5, 1.4, 1.2, 1.4)))
STILL = dict(fc="#E4E8EA", ec="none")
TOLERANCE = (dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Tolerance")
#: b's three runs: label, colour, line style, marker
RUNS = {"none": ("Undisturbed", RAK, "-", "o"), "push": ("Push", "#9A5B23", (0, (4, 1.6)), "s"),
        "noise": ("Noise", "#2C656B", (0, (1.2, 1.2)), "D")}
#: c's arms: run name, label, task
ARMS = (("tiago7", "TIAGo, 7 DoF arm", "pose"), ("generic7", "Synthetic 7 DoF arm", "pose"),
        ("tiago4", "TIAGo, 4 DoF arm (position only)", "position"))


def ratio_axis(ax):
    ax.set_yscale("log")
    ax.set_ylim(.02, 20)
    ticks = (.03, .1, .3, 1, 3, 10)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axhspan(.02, 1, color=GOAL_FILL, lw=0, zorder=0)
    ax.axhline(1, color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)


def look(key, lw=1.0, ms=2.6):
    _, colour, line, marker = RUNS[key]
    return dict(color=colour, ls=line, lw=lw, marker=marker, ms=ms, mfc=colour if key == "none" else "white",
                mec=colour, mew=.6)


def draw():
    with matplotlib.style.context(style("rak-figS1"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        one = one_reach(fig)
        disturbed, medians = disturbance(fig)
        arms = arm_table(fig, disturbed)
        effect = encoding_table(fig)
        fig.save(NAME)
    csvout("figS1_a_one_reach.csv", ["time_s", "position_error_mm", "orientation_error_deg"], one[0])
    csvout("figS1_a_events.csv", ["event", "time_s", "definition"], one[1])
    csvout("figS1_b_median_error_over_tolerance.csv", ["time_s"] + list(RUNS),
           [[t] + [medians[k][i] for k in RUNS] for i, t in enumerate(GRID)])
    csvout("figS1_c_kinematic_arm.csv", ["row", "reaches", "reached", "ci95_low", "ci95_high"]
           + ["%s_%s" % (q, s) for q in ("final_position_mm", "final_orientation_deg", "time_to_reach_s", "path_length_mm")
              for s in ("median", "q25", "q75")], arms)
    csvout("figS1_d_predictive_encoding_paired.csv", ["plant", "gain_per_s", "kernel_seed", "reached_without",
                                                      "reached_with", "path_length_change_mm", "ci95_low", "ci95_high",
                                                      "wilcoxon_p", "time_to_reach_change_s", "time_ci95_low",
                                                      "time_ci95_high", "time_wilcoxon_p"], effect)


def one_reach(fig):
    """a: one reach's position and orientation error over tolerance, with the events that score it."""

    r = next(r for r in rows("gazebo") if r["index"] == 0)
    arrival = goal_arrival_s(np.asarray(r["start"], float), r["goal_lpy"], r["goal_position"])
    entry = r["time_to_reach_s"]
    end = r["settled_s"] if r["settled_s"] is not None else r["duration_s"]
    t = np.asarray(r["t"], float)
    position = np.asarray(r["error_reach"], float) * RADIUS_MM
    orientation = np.asarray(r["error_deg"], float)
    fig.heading(3, 5.5, "a", "How one reach is scored")
    fig.key_row(11, [(dict(color=RAK, lw=1.1), "Position"), (dict(color=RAK, lw=1.0, ls=(0, (1.2, 1.2))), "Orientation"),
                     (ARRIVAL, "Goal arrives"), (INSIDE, "Stays within"), (STILL, "Still 2 s, ends")],
                handle=3.8, gap=2.4, span=(2, 89))
    ax = fig.axes(14, 17, 72, 32)
    ratio_axis(ax)
    ax.axvspan(end - 2.0, end, zorder=0, lw=0, **STILL)
    ax.axvline(arrival, zorder=2, **ARRIVAL)
    ax.axvline(entry, zorder=2, **INSIDE)
    ax.plot(t, position / TOL_MM, color=RAK, lw=1.1, zorder=3)
    ax.plot(t, orientation / TOL_DEG, color=RAK, lw=1.0, ls=(0, (1.2, 1.2)), zorder=3)
    ax.set(xlim=(0, 20), xticks=[0, 5, 10, 15, 20], xlabel="Time from reach onset (s)", ylabel="Error / tolerance")
    events = [["encoded_goal_at_goal", arrival, "recomputed from the start and goal with the session's travel rules"],
              ["within_tolerance_from_here_on", entry, "first sample after which both errors stay within tolerance"],
              ["trial_end", end, "2 s with the hand still after the encoded goal arrived (settled_s), or 25 s"],
              ["reached", int(r["reached"]), "judged at the final sample"]]
    return list(zip(t, position, orientation)), events


def disturbance(fig):
    """b: median pose error over tolerance of the same 20 targets, undisturbed, pushed and with noise."""

    undisturbed = [r for r in rows("reach", seed=1) if r["index"] < 20]
    data = {"none": undisturbed, "push": rows("robustness", condition="push"),
            "noise": rows("robustness", condition="noise")}
    for key, rs in data.items():
        assert [int(r["index"]) for r in rs] == list(range(20)), key
        for r, r0 in zip(rs, undisturbed):
            assert np.allclose(r["start"], r0["start"]) and np.allclose(r["goal_position"], r0["goal_position"]), key
    fig.heading(92, 5.5, "b", "Reaching under disturbance")
    fig.key_row(11, [(look(k), RUNS[k][0]) for k in RUNS] + [TOLERANCE], handle=4.5, gap=3.5, span=(92, 178))
    ax = fig.axes(103, 17, 73, 32)
    ratio_axis(ax)
    ax.axvline(ONSET_S, color=GREY, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.text(ONSET_S + .35, 6.5, "Push", fontsize=NOTE_PT, color=GREY, va="center")
    medians = {}
    for n, (key, rs) in enumerate(data.items()):
        ratio = [np.maximum(course(r, "error_reach", "final_error_reach", RADIUS_MM) / TOL_MM,
                            course(r, "error_deg", "final_error_deg", 1) / TOL_DEG) for r in rs]
        medians[key] = np.median(ratio, axis=0)
        marks = [int(round(s / .05)) for s in np.arange(4 + 1.6 * n, LIMIT_S, 5)]
        ax.plot(GRID, medians[key], markevery=marks, zorder=3, **look(key, lw=1.05))
    ax.set(xlim=(0, LIMIT_S), xticks=[0, 5, 10, 15, 20, 25], xlabel="Time from reach onset (s)",
           ylabel="Pose error / tolerance")
    return data, medians


def header(ax, width, first, columns, group=None):
    """A table's bold column labels, its rule, and an optional group label over some columns (Fig. 3 alt d's style)."""

    if group is not None:
        label, left, right = group
        ax.text((left + right) / 2, .6, label, ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
        ax.plot([left, right], [3.4, 3.4], color=PALE, lw=.5)
    for x, label in columns:
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold", linespacing=1.05)
    ax.text(0, 8.6, first, ha="left", va="bottom", fontsize=TICK_PT, fontweight="bold")
    ax.plot([0, width], [9.4, 9.4], color=INK, lw=.6)


def arm_table(fig, disturbed):
    """c: RAK on the kinematic arm, every arm and seed, and the disturbance runs of b."""

    fig.heading(3, 63, "c", "RAK on the kinematic arm")
    ax = fig.axes(3, 66, 173, 46)
    ax.set(xlim=(0, 173), ylim=(46, 0))
    ax.axis("off")
    columns = [(54, "Kernel\nseed"), (67, "Reached"), (82, "95% interval"), (102, "Final position\nerror (mm)"),
               (122, "Final orientation\nerror (°)"), (143, "Time to reach\ntarget (s)"), (163, "Path length\n(mm)")]
    header(ax, 173, "Arm and run", columns, ("Median (IQR)", 92, 172))
    blocks = [("30 targets, no disturbance", [(label, seed, arm, task, rows("reach", arm, seed=seed))
                                              for arm, label, task in ARMS for seed in ((1, 2, 3) if arm == "tiago7" else (1,))]),
              ("TIAGo, 7 DoF arm, the first 20 targets",
               [(label, 1, "tiago7", "pose", disturbed[k]) for k, label in
                (("none", "Undisturbed"), ("push", "Push, 0.3 rad at 2 s"), ("noise", "Noise, 100 pA"))])]
    out, y = [], 12.6
    for title, entries in blocks:
        ax.text(0, y, title, ha="left", va="center", fontsize=TICK_PT, fontstyle="italic", color=GREY)
        y += 3.4
        for label, seed, arm, task, rs in entries:
            radius = workspace(get_chain(arm)).radius * 1000
            n = success_summary([r["reached"] for r in rs])
            quantities = (np.array([r["final_error_reach"] for r in rs]) * radius,
                          np.array([r["final_error_deg"] for r in rs]),
                          np.array([r["time_to_reach_s"] if r["reached"] and r["time_to_reach_s"] is not None else LIMIT_S
                                    for r in rs]),
                          np.array([r["path_reach"] for r in rs]) * radius)
            quartiles = [np.percentile(q, [50, 25, 75]) for q in quantities]
            ax.text(2.5, y, label, ha="left", va="center", fontsize=TICK_PT)
            cells = ["%d" % seed, "%d/%d" % (n["reached"], n["n"]), "%.0f–%.0f%%" % tuple(100 * np.array(n["ci"]))]
            cells += ["–" if k == 1 and task == "position" else
                      ("%.2f (%.2f–%.2f)" if k == 1 else "%.0f (%.0f–%.0f)" if k == 3 else "%.1f (%.1f–%.1f)") % tuple(q)
                      for k, q in enumerate(quartiles)]
            for (x, _), cell in zip(columns, cells):
                ax.text(x, y, cell, ha="center", va="center", fontsize=TICK_PT)
            out.append(["%s, kernel seed %d" % (label, seed), n["n"], n["reached"], *n["ci"], *np.concatenate(quartiles)])
            y += 3.4
    ax.plot([0, 173], [y - 1.4, y - 1.4], color=INK, lw=.6)
    return out


def encoding_table(fig):
    """d: with minus without predictive encoding, paired by target, per plant, gain and seed."""

    fig.heading(3, 118, "d", "Predictive encoding, paired by target")
    ax = fig.axes(3, 121, 173, 36)
    ax.set(xlim=(0, 173), ylim=(36, 0))
    ax.axis("off")
    columns = [(42, "Control gain\n(s⁻¹)"), (59, "Kernel\nseed"), (78, "Without"), (95, "With"),
               (124, "Path length\n(mm)"), (155, "Time to reach\ntarget (s)")]
    header(ax, 173, "Plant", columns)
    ax.text(86.5, .6, "Reached", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([70, 103], [3.4, 3.4], color=PALE, lw=.5)
    ax.text(139.5, .6, "With − without, median (95% interval)", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([110, 169], [3.4, 3.4], color=PALE, lw=.5)
    out, y = [], 12.6
    for bench, plant, gain, seed in (("reach", "Kinematic arm", 1., 1), ("reach", "Kinematic arm", 1., 2),
                                     ("reach", "Kinematic arm", 1., 3), ("gain", "Kinematic arm", 1.5, 1),
                                     ("gain", "Kinematic arm", 2., 1), ("gazebo", "Gazebo", 1., 1)):
        without, with_ = matched(bench, gain, seed)
        path = paired([r["path_reach"] * RADIUS_MM for r in with_], [r["path_reach"] * RADIUS_MM for r in without])
        time = paired(censored([r["time_to_reach_s"] for r in with_], LIMIT_S),
                      censored([r["time_to_reach_s"] for r in without], LIMIT_S))
        reached = [sum(bool(r["reached"]) for r in rs) for rs in (without, with_)]
        cells = ["%g" % gain, "%d" % seed, "%d/30" % reached[0], "%d/30" % reached[1],
                 "%.0f (%.0f to %.0f)" % (path["median_difference"], *path["ci"]),
                 "%.2f (%.2f to %.2f)" % (time["median_difference"], *time["ci"])]
        ax.text(0, y, plant, ha="left", va="center", fontsize=TICK_PT)
        for (x, _), cell in zip(columns, cells):
            ax.text(x, y, cell.replace("-", "−"), ha="center", va="center", fontsize=TICK_PT)
        out.append([plant, gain, seed, *reached, path["median_difference"], *path["ci"], path["p"],
                    time["median_difference"], *time["ci"], time["p"]])
        y += 3.4
    ax.plot([0, 173], [y - 1.4, y - 1.4], color=INK, lw=.6)
    return out
