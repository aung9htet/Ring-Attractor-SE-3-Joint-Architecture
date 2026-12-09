"""Fig. 3 (alternate): pose reaching in Gazebo, every model on the same 30 TIAGo targets, in the style of Figs. 1-2 (alt).

a, b  position and orientation error against time from reach onset: the median over the 30 targets, on the log axes
      shared with Fig. 4 (alt): every reach starts about 255 mm and 55 degrees away, and the models differ in where
      they settle. A trial ends once the hand has settled; from then on it keeps its final error (the hand stays where
      it stopped), to 25 s.
c     each target's final position and orientation error; the box is the tolerance (40.3 mm, 5 degrees): a target is
      reached when its final pose is inside it
d     per model: targets reached with the 95% Wilson interval, and median (IQR) final errors, time to reach the
      target (from when the hand stays within tolerance to the end of the trial; missed targets at 25 s) and the
      distance the hand travelled (path length)

``python3 -B -m analysis figure fig3_alt`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host)
prints it to PDF and PNG.
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from benchmark.statistics import success_summary

from .alt_style import GOAL, GOAL_FILL, GREY, INK, MODEL, NOTE_PT, PALE, TICK_PT, Page, error_axis, style
from .figures import LIMIT_S, RADIUS_MM, TOL_DEG, TOL_MM, baseline_rows, csvout, rows

NAME = "fig3_reaching_alt"
WIDTH_MM, HEIGHT_MM = 178, 164
GRID = np.round(np.arange(0, LIMIT_S + 1e-9, .05), 2)          # s from reach onset
RAK_KEYS = ("rak", "rak_pe")


def trials():
    """Every model's 30 Gazebo trials, checked to be the same targets (index, start and goal)."""

    out = {}
    for key in MODEL:
        out[key] = (rows("gazebo", method="matrix") if key == "rak" else rows("gazebo", method="lead") if key == "rak_pe"
                    else baseline_rows(key))
    reference = out["rak"]
    for key, rs in out.items():
        assert [int(r["index"]) for r in rs] == list(range(30)), key
        for r, r0 in zip(rs, reference):
            for field in ("start", "goal_lpy", "goal_position"):
                assert np.allclose(r[field], r0[field], atol=1e-4), (key, r["index"], field)
    return out


def course(r, field, final, scale):
    """One trial's error on GRID: its recorded samples, then its final error from the end of the trial on."""

    t = np.append(np.asarray(r["t"], float), max(r["duration_s"], r["t"][-1]))
    e = np.append(np.asarray(r[field], float), r[final]) * scale
    return np.interp(GRID, t, e, left=e[0], right=e[-1])


def draw():
    data = trials()
    with matplotlib.style.context(style("rak-fig3-alt"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        medians = in_time(fig, data)
        finals = final_errors(fig, data)
        summary = table(fig, data)
        fig.save(NAME)
    csvout("fig3_alt_ab_median_error.csv", ["time_from_onset_s"] + ["%s_%s" % (key, q) for key in MODEL
                                                                     for q in ("position_mm", "orientation_deg")],
           [[t] + [medians[key][q][i] for key in MODEL for q in (0, 1)] for i, t in enumerate(GRID)])
    csvout("fig3_alt_c_final_errors.csv", ["model", "target_index", "final_position_error_mm",
                                           "final_orientation_error_deg", "reached"], finals)
    csvout("fig3_alt_d_summary.csv", ["model", "targets", "reached", "wilson_low", "wilson_high"]
           + ["%s_%s" % (q, s) for q in ("final_position_mm", "final_orientation_deg", "time_to_reach_s", "path_length_mm")
              for s in ("median", "q25", "q75")], summary)


def look(key, lw=1.0, ms=2.8):
    """A model's line and marker, as drawn in a and b."""

    _, colour, line, marker = MODEL[key]
    return dict(color=colour, ls=line, lw=lw, marker=marker, ms=ms, mfc=colour if key in RAK_KEYS else "white",
                mec=colour, mew=.6)


def in_time(fig, data):
    """a, b: median position and orientation error over the 30 targets against time, every model."""

    medians = {}
    for key, rs in data.items():
        medians[key] = (np.median([course(r, "error_reach", "final_error_reach", RADIUS_MM) for r in rs], axis=0),
                        np.median([course(r, "error_deg", "final_error_deg", 1) for r in rs], axis=0))
    fig.key_row(11, [(look(key), MODEL[key][0]) for key in MODEL]
                + [(dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Tolerance")])
    for j, (letter, title, tolerance) in enumerate((("a", "Position error", TOL_MM), ("b", "Orientation error", TOL_DEG))):
        x = 3 + 89 * j
        fig.heading(x, 5.5, letter, title)
        ax = fig.axes(x + 11, 17, 72, 38)
        error_axis(ax, j, tolerance)
        for n, (key, (name, colour, line, marker)) in enumerate(MODEL.items()):
            # markers 4 s apart, staggered between models so they do not sit on each other
            marks = [int(round(s / .05)) for s in np.arange(1 + .6 * n, LIMIT_S, 4)]
            ax.plot(GRID, medians[key][j], color=colour, ls=line, lw=1.15 if key in RAK_KEYS else .95, marker=marker,
                    markevery=marks, ms=2.6, mfc=colour if key in RAK_KEYS else "white", mec=colour, mew=.6, zorder=3)
        ax.set(xlim=(0, LIMIT_S), xticks=[0, 5, 10, 15, 20, 25], xlabel="Time from reach onset (s)")
    return medians


def final_errors(fig, data):
    """c: every target's final pose error, one panel per model; inside the box = reached."""

    fig.heading(3, 67, "c", "Final pose error")
    every = [r for rs in data.values() for r in rs]
    xmax = max(r["final_error_reach"] for r in every) * RADIUS_MM * 1.08
    ymax = max(r["final_error_deg"] for r in every) * 1.1
    out = []
    width, gap = 25.2, 2.6
    for j, (key, (name, colour, _, marker)) in enumerate(MODEL.items()):
        rs = data[key]
        ax = fig.axes(14 + j * (width + gap), 77, width, 30)
        ax.add_patch(Rectangle((0, 0), TOL_MM, TOL_DEG, fc=GOAL_FILL, ec="none", zorder=0))
        ax.plot([TOL_MM, TOL_MM, 0], [0, TOL_DEG, TOL_DEG], color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)
        ax.text(.6, TOL_DEG + .3, "Tolerance", ha="left", va="bottom", fontsize=NOTE_PT + .3, color=GOAL)
        x = np.array([r["final_error_reach"] for r in rs]) * RADIUS_MM
        y = np.array([r["final_error_deg"] for r in rs])
        ok = np.array([r["reached"] for r in rs], bool)
        if marker in "x+":                                   # line markers: one colour
            ax.scatter(x, y, s=10, marker=marker, color=colour, linewidths=.65, zorder=3, clip_on=False)
        else:
            ax.scatter(x, y, s=10, marker=marker, facecolors=colour if key in RAK_KEYS else "white", edgecolors=colour,
                       linewidths=.65, zorder=3, clip_on=False)
        ax.text(.5, 1.04, name.replace(", predictive", ",\npredictive"), transform=ax.transAxes, ha="center",
                va="bottom", fontsize=TICK_PT + .4, fontweight="bold", linespacing=1.05)
        ax.set(xlim=(0, xmax), ylim=(0, ymax), xticks=[0, 20, TOL_MM], yticks=[0, TOL_DEG])
        ax.set_xticklabels(["0", "20", "40.3"])
        if j == 0:
            ax.set_ylabel("Final orientation error (°)")
            ax.set_yticklabels(["0", "5"])
        else:
            ax.tick_params(labelleft=False)
        out += [[key, int(r["index"]), a, b, int(o)] for r, a, b, o in zip(rs, x, y, ok)]
    fig.text(14 + (6 * width + 5 * gap) / 2, 115, "Final position error (mm)", ha="center", va="baseline")
    return out


def table(fig, data):
    """d: per model, targets reached and the medians (IQR) of the final errors, time to reach and path length."""

    fig.heading(3, 124, "d", "Reaching summary")
    ax = fig.axes(3, 127, 173, 35)
    ax.set(xlim=(0, 173), ylim=(35, 0))
    ax.axis("off")
    columns = [(44, "Reached"), (63, "95% interval"), (87, "Final position\nerror (mm)"),
               (111, "Final orientation\nerror (°)"), (135, "Time to reach\ntarget (s)"), (158, "Path length\n(mm)")]
    ax.text(123, .6, "Median (IQR)", ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
    ax.plot([80, 166], [3.4, 3.4], color=PALE, lw=.5)
    for x, label in columns:
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold", linespacing=1.05)
    ax.text(2, 8.6, "Model", ha="left", va="bottom", fontsize=TICK_PT, fontweight="bold")
    for y, lw in ((9.4, .6), (30.4, .6)):
        ax.plot([0, 173], [y, y], color=INK, lw=lw)
    out = []
    for i, key in enumerate(MODEL):
        rs, y = data[key], 12.3 + 3.25 * i
        summary = success_summary([r["reached"] for r in rs])
        quantities = (np.array([r["final_error_reach"] for r in rs]) * RADIUS_MM,
                      np.array([r["final_error_deg"] for r in rs]),
                      np.array([r["time_to_reach_s"] if r["reached"] and r["time_to_reach_s"] is not None else LIMIT_S
                                for r in rs]),
                      np.array([r["path_reach"] for r in rs]) * RADIUS_MM)
        quartiles = [np.percentile(q, [50, 25, 75]) for q in quantities]
        props = look(key)
        ax.add_line(Line2D([2, 7], [y, y], color=props["color"], ls=props["ls"], lw=props["lw"]))
        ax.plot(4.5, y, ls="none", **{k: props[k] for k in ("marker", "ms", "mfc", "mec", "mew", "color")})
        ax.text(9, y, MODEL[key][0], ha="left", va="center", fontsize=TICK_PT)
        cells = ["%d/30" % summary["reached"], "%.0f–%.0f%%" % tuple(100 * np.array(summary["ci"]))]
        cells += [("%.2f (%.2f–%.2f)" if k == 1 else "%.0f (%.0f–%.0f)" if k == 3 else "%.1f (%.1f–%.1f)") % tuple(q)
                  for k, q in enumerate(quartiles)]
        for (x, _), text in zip(columns, cells):
            ax.text(x, y, text, ha="center", va="center", fontsize=TICK_PT)
        out.append([key, summary["n"], summary["reached"], *summary["ci"], *np.concatenate(quartiles)])
    straight = np.percentile([r["start_error_reach"] * RADIUS_MM for r in data["rak"]], [50, 25, 75])
    ax.text(173, 33.2, "Straight line from start to goal: %.0f (%.0f–%.0f) mm, the same 30 targets for every model"
            % tuple(straight), ha="right", va="center", fontsize=NOTE_PT, color=GREY)
    return out
