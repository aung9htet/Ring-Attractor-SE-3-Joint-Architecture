"""Fig. 4 (alternate): joint loss and neuron loss; in the style of Figs. 1-3 (alt).

Joint loss: at 2 s one joint fails, in one of three ways, and holds its angle to the end of the trial; its angle is
still sensed in every case. Its servo stops (the robot's actuator jams; no neurons are touched), or that joint's own
gain populations and setpoint ring are silenced, or that joint's own correction populations are silenced; the
names are Fig. 1 (alt)'s motif names (11, 12 and 9). Every other population is untouched. Neuron loss: 10% of the
neurons of the whole network or of one motif group are silenced, no joint singled out.

a, b  RAK on the kinematic arm, one joint stopped at 2 s (the same joint per target in every condition): median
      position and orientation error over the 90 reaches (30 targets x kernel seeds 1-3) against time, on the log axes
      of Fig. 3 (alt); after a trial ends it keeps its final error
c     how the reaches of a, b ended: targets reached (Wilson 95% interval) and the median (IQR) final errors
d     10% of neurons silenced: the hand-pose estimate on the 30 held poses (median per silencing mask, 3 masks), and
      closed-loop reaching with the whole network silenced
e     every model in Gazebo on Fig. 3's 30 targets with each target's pre-assigned joint's servo stopped from the start (the model
      is not told): targets reached with and without it, and the median (IQR) final errors with it

``python3 -B -m analysis figure fig4_alt`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host)
prints it to PDF and PNG.
"""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.lines import Line2D

from benchmark.statistics import success_summary

from .alt_style import GOAL, GOAL_FILL, GREY, INK, MODEL, NOTE_PT, PALE, TICK_PT, Page, error_axis, style
from .common import DATA, read
from .fig3_alt import GRID, course, trials
from .figures import (CONDITIONS, JL, LIMIT_S, ONSET_S, RADIUS_MM, TOL_DEG, TOL_MM, csvout, intact_rows,
                      stuck_gazebo)

NAME = "fig4_joint_loss_alt"
WIDTH_MM, HEIGHT_MM = 178, 142

SEEDS = (1, 2, 3)
#: the four conditions of a-c, named with Fig. 1 (alt)'s motifs: name, colour, line style, marker (intact keeps RAK's look
#: from Fig. 1 alt a). The runs call them intact, lock, motor and allocation.
CONDITION = {"intact": ("Intact", MODEL["rak"][1], "-", "o"), "lock": ("Servo stopped", "#9A5B23", (0, (4, 1.6)), "s"),
             "motor": ("Gain populations and setpoint ring silenced", "#B2477D", (0, (5, 1.4, 1.2, 1.4)), "v"),
             "allocation": ("Correction populations silenced", "#3E7F45", (0, (1.2, 1.2)), "D")}


def look(c, lw=1.0, ms=2.6):
    _, colour, line, marker = CONDITION[c]
    return dict(color=colour, ls=line, lw=lw, marker=marker, ms=ms, mfc=colour if c == "intact" else "white",
                mec=colour, mew=.6)


def draw():
    data = {(c, s): JL[(c, s)]["rows"] for c in CONDITIONS for s in SEEDS}
    data.update({("intact", s): intact_rows(s) for s in SEEDS})
    for (c, s), rs in data.items():
        assert sorted(int(r["index"]) for r in rs) == list(range(30)), (c, s)
    with matplotlib.style.context(style("rak-fig4-alt"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        fig.key_row(11, [(look(c), CONDITION[c][0]) for c in CONDITION]
                    + [(dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Tolerance")])
        courses = in_time(fig, data)
        outcome = summary(fig, data)
        silenced = neurons(fig, data)
        stuck = all_models(fig)
        fig.save(NAME)
    csvout("fig4_alt_ab_median_error.csv", ["time_s"] + ["%s_%s" % (c, q) for c in CONDITION
                                                          for q in ("position_mm", "orientation_deg")],
           [[t] + [courses[c][q][i] for c in CONDITION for q in (0, 1)] for i, t in enumerate(GRID)])
    csvout("fig4_alt_e_servo_stopped_final_errors.csv", ["model", "target_index", "stopped_joint_one_based",
                                                 "final_position_error_mm", "final_orientation_error_deg", "reached"],
           stuck)
    csvout("fig4_alt_c_summary.csv", ["condition", "reached", "reaches", "ci95_low", "ci95_high",
                                      "final_position_error_mm_median", "final_position_error_mm_q25",
                                      "final_position_error_mm_q75", "final_orientation_error_deg_median",
                                      "final_orientation_error_deg_q25", "final_orientation_error_deg_q75"], outcome)
    csvout("fig4_alt_d_neurons_silenced.csv", ["measure", "group", "mask_seed", "orientation_deg_or_reached",
                                               "position_mm_or_targets"], silenced)


def in_time(fig, data):
    """a, b: median position and orientation error of the 90 reaches per condition, joint stopped at 2 s."""

    courses = {}
    for c in CONDITION:
        rs = [r for s in SEEDS for r in data[(c, s)]]
        courses[c] = (np.median([course(r, "error_reach", "final_error_reach", RADIUS_MM) for r in rs], axis=0),
                      np.median([course(r, "error_deg", "final_error_deg", 1) for r in rs], axis=0))
    for j, (letter, title, tolerance) in enumerate((("a", "Position error", TOL_MM), ("b", "Orientation error", TOL_DEG))):
        x = 3 + 89 * j
        fig.heading(x, 5.5, letter, title)
        ax = fig.axes(x + 11, 17, 72, 38)
        error_axis(ax, j, tolerance)
        ax.axvline(ONSET_S, color=GREY, lw=.7, ls=(0, (3, 2)), zorder=1)
        ax.text(ONSET_S + .35, .97, "One joint fails", transform=ax.get_xaxis_transform(), fontsize=NOTE_PT, color=GREY,
                va="top")
        for n, c in enumerate(CONDITION):
            marks = [int(round(s / .05)) for s in np.arange(4 + .8 * n, LIMIT_S, 5)]
            ax.plot(GRID, courses[c][j], markevery=marks, zorder=3, **look(c, lw=1.1 if c == "intact" else .95))
        ax.set(xlim=(0, LIMIT_S), xticks=[0, 5, 10, 15, 20, 25], xlabel="Time from reach onset (s)")
    return courses


def all_models(fig):
    """f: every model in Gazebo with the servo of each target's joint stopped from the start, against its intact run (Fig. 3)."""

    fig.heading(3, 105, "e", "Every model with one joint servo stopped (Gazebo)")
    intact = {key: rs for key, rs in trials().items()}
    runs = {key: stuck_gazebo(key)[1] for key in MODEL}
    ax = fig.axes(3, 108, 173, 32)
    ax.set(xlim=(0, 173), ylim=(32, 0))
    ax.axis("off")
    columns = [(50, "Intact"), (72, "Servo\nstopped"), (96, "95% interval\n(servo stopped)"), (124, "Final position\nerror (mm)"),
               (152, "Final orientation\nerror (°)")]
    ax.text(61, .6, "Targets reached", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([42, 80], [3.4, 3.4], color=PALE, lw=.5)
    ax.text(138, .6, "Servo stopped, median (IQR)", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([112, 165], [3.4, 3.4], color=PALE, lw=.5)
    for x, label in columns:
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold", linespacing=1.05)
    ax.text(2, 8.6, "Model", ha="left", va="bottom", fontsize=TICK_PT, fontweight="bold")
    for y in (9.4, 30.4):
        ax.plot([0, 173], [y, y], color=INK, lw=.6)
    out = []
    for i, (key, (name, colour, line, marker)) in enumerate(MODEL.items()):
        rs, y = runs[key], 12.3 + 3.25 * i
        assert [int(r["index"]) for r in rs] == list(range(30)), key
        summary = success_summary([r["reached"] for r in rs])
        position_mm = np.percentile([r["final_error_reach"] * RADIUS_MM for r in rs], [50, 25, 75])
        orientation = np.percentile([r["final_error_deg"] for r in rs], [50, 25, 75])
        ax.add_line(Line2D([2, 7], [y, y], color=colour, ls=line, lw=1.0))
        ax.plot(4.5, y, ls="none", marker=marker, ms=2.8, color=colour, mec=colour, mew=.6,
                mfc=colour if key in ("rak", "rak_pe") or marker in "x+" else "white")
        ax.text(9, y, name, ha="left", va="center", fontsize=TICK_PT)
        cells = ["%d/30" % sum(bool(r["reached"]) for r in intact[key]), "%d/30" % summary["reached"],
                 "%.0f–%.0f%%" % tuple(100 * np.array(summary["ci"])), "%.1f (%.1f–%.1f)" % tuple(position_mm),
                 "%.1f (%.1f–%.1f)" % tuple(orientation)]
        for (x, _), text in zip(columns, cells):
            ax.text(x, y, text, ha="center", va="center", fontsize=TICK_PT)
        out += [[key, int(r["index"]), int(r["disabled_joint"]) + 1 if r.get("disabled_joint") is not None else "",
                 r["final_error_reach"] * RADIUS_MM, r["final_error_deg"], int(bool(r["reached"]))] for r in rs]
    return out


def summary(fig, data):
    """c: the end of every reach of a, b: targets reached (95% interval) and the median (IQR) final errors."""

    fig.heading(3, 67, "c", "Reach outcome after one joint fails")
    ax = fig.axes(3, 70, 104, 33)
    ax.set(xlim=(0, 104), ylim=(33, 0))
    ax.axis("off")
    columns = [(51, "Reached"), (62.5, "95% interval"), (78, "Final position\nerror (mm)"), (95, "Final orientation\nerror (°)")]
    ax.text(86.5, .6, "Median (IQR)", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([70, 103], [3.4, 3.4], color=PALE, lw=.5)
    for x, label in columns:
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold", linespacing=1.05)
    ax.text(0, 8.6, "Condition", ha="left", va="bottom", fontsize=TICK_PT, fontweight="bold")
    ax.plot([0, 103.5], [9.4, 9.4], color=INK, lw=.6)
    out, y = [], 12.6
    for c in CONDITION:
        rs = [r for s in SEEDS for r in data[(c, s)]]
        assert len(rs) == 90, (c, len(rs))
        n = success_summary([r["reached"] for r in rs])
        position_mm = np.percentile([r["final_error_reach"] * RADIUS_MM for r in rs], [50, 25, 75])
        orientation = np.percentile([r["final_error_deg"] for r in rs], [50, 25, 75])
        handle = look(c, lw=1.0, ms=2.6)
        ax.add_line(Line2D([0, 5], [y, y], **{k: v for k, v in handle.items() if k in ("color", "ls", "lw")}))
        ax.plot(2.5, y, ls="none", **{k: v for k, v in handle.items() if k in ("marker", "ms", "mfc", "mec", "mew", "color")})
        ax.text(6.5, y, CONDITION[c][0], ha="left", va="center", fontsize=TICK_PT)
        cells = ("%d/%d" % (n["reached"], n["n"]), "%.0f–%.0f%%" % (100 * n["ci"][0], 100 * n["ci"][1]),
                 "%.1f (%.1f–%.1f)" % tuple(position_mm), "%.2f (%.2f–%.2f)" % tuple(orientation))
        for (x, _), cell in zip(columns, cells):
            ax.text(x, y, cell, ha="center", va="center", fontsize=TICK_PT)
        out.append([c, n["reached"], n["n"], n["ci"][0], n["ci"][1], *position_mm, *orientation])
        y += 3.4
    ax.plot([0, 103.5], [y - 1.4, y - 1.4], color=INK, lw=.6)
    return out


def neurons(fig, data):
    """f: 10% of neurons silenced: hand-pose estimate error on the held poses, and reaching."""

    fig.heading(112, 67, "d", "10% of neurons silenced")
    audit = read(DATA / "sensitivity_metrics.json")
    base = audit["baseline"]
    groups = [("all", "Whole network"), ("rings", "Joint-state ring attractors"), ("value", "Pose-computation populations"),
              ("sheets", "Position-sheet populations")]
    ax = fig.axes(112, 70, 64, 36)
    ax.set(xlim=(0, 64), ylim=(36, 0))
    ax.axis("off")
    ax.text(0, 8.6, "Silenced", fontsize=TICK_PT, fontweight="bold", va="bottom")
    for x, label in ((38, "Position\nerror (mm)"), (55.5, "Orientation\nerror (°)")):
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold", linespacing=1.05)
    ax.plot([0, 64], [9.4, 9.4], color=INK, lw=.6)
    out, y = [], 12.6
    rows_ = [("None (intact)", [base["orientation_median_deg"]], [base["position_median_mm"]])]
    for name, label in groups:
        hits = [row for row in audit["runs"] if np.isclose(float(row["lesion"]["fraction"]), .1)
                and ("all" if len(row["lesion"]["classes"]) == 3 else row["lesion"]["classes"][0]) == name]
        assert len(hits) == 3, (name, len(hits))
        rows_.append((label, [h["orientation_median_deg"] for h in hits], [h["position_median_mm"] for h in hits]))
        out += [["held_pose_10pct", name, int(h["lesion"]["lesion_seed"]), h["orientation_median_deg"],
                 h["position_median_mm"]] for h in hits]
    for label, ori, pos in rows_:
        ax.text(0, y, label, va="center", fontsize=TICK_PT)
        for x, values, digits in ((38, pos, 0), (55.5, ori, 2 if max(ori) < 10 else 1)):
            text = ("%.*f" % (digits, values[0]) if len(values) == 1 else
                    "%.*f (%.*f–%.*f)" % (digits, np.median(values), digits, min(values), digits, max(values)))
            ax.text(x, y, text, ha="center", va="center", fontsize=TICK_PT)
        y += 3.4
    ax.plot([0, 64], [y - 1.4, y - 1.4], color=INK, lw=.6)
    loss = JL[("loss0.1_all_l1", 1)]["rows"]
    lost, kept = (success_summary([r["reached"] for r in rs]) for rs in (loss, data[("intact", 1)]))
    out += [["closed_loop", "intact", 1, kept["reached"], kept["n"]], ["closed_loop", "all", 1, lost["reached"], lost["n"]]]
    return out
