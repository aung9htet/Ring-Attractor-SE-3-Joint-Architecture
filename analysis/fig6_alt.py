"""Fig. 6 (alternate): where in TIAGo's workspace the RAK model's final pose error is larger; in the style of Figs. 1-5
(alt). The data, the ball, its cells and the colours are those of ``analysis/fig7.py`` (its docstring has the details):

a     the TIAGo render in its reach ball (centre at the shoulder, radius L = the summed links), each direction coloured
      by the median final position error of its targets in every shell; targets at their place (faded behind the robot)
b     each distance shell as an equal-area map seen from the robot (azimuth from its front; height = sin(elevation)),
      each cell coloured by the median of its targets; grey hatched: out of reach
c     the final orientation error for every combination of the goal's lift, pitch and yaw ranges, per distance shell
      and in all: mean ± standard deviation over the reaches (bold: the largest mean of each column)

``python3 -B -m analysis figure fig6_alt`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host)
prints it to PDF and PNG.
"""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib import cm
from matplotlib.patches import Rectangle

from .alt_style import GOAL, GREY, INK, NOTE_PT, PALE, TICK_PT, Page, style
from .fig7 import (ERROR_CMAP, NORM, NOT_MEASURED, OUT_OF_REACH, OUT_OF_REACH_LINES, SHELL_NAMES, TOL_FRAC, cell_table,
                   draw_render, equal_area, exports, orientation_rows, targets)

NAME = "fig6_workspace_alt"
WIDTH_MM, HEIGHT_MM = 178, 207


def maps(fig, data, table):
    """b: the three shells as equal-area maps, the colour bar with the tolerance on it, and the key."""

    fig.heading(110, 5.5, "b", "Each distance shell, seen from the shoulder")
    for k in range(3):
        ax = fig.axes(119, 11 + k * 25.5, 50, 20.5)
        equal_area(ax, data, table, k, bottom=(k == 2))
    cax = fig.axes(119, 92.5, 50, 2.4)
    bar = fig.fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=ERROR_CMAP), cax=cax, orientation="horizontal",
                           extend="max", ticks=[0, 10, 20, 30, 40, 50])
    bar.set_label("Final position error (mm)", fontsize=TICK_PT, labelpad=2)
    bar.ax.tick_params(labelsize=TICK_PT, length=2)
    bar.outline.set_linewidth(.4)
    tolerance = 1000 * TOL_FRAC * data["layout"]["radius"]
    cax.axvline(tolerance, color=GOAL, lw=.9, ls=(0, (2, 1)))
    cax.text(tolerance, 1.5, "Tolerance %.1f" % tolerance, transform=cax.get_xaxis_transform(), ha="center",
             va="bottom", fontsize=NOTE_PT, color=GOAL)
    key = fig.axes(119, 103, 50, 3)
    key.set(xlim=(0, 50), ylim=(-1, 1))
    key.axis("off")
    unmeasured = bool(np.any(table["reachable_cell"] & (table["n_cell"] == 0)))
    entries = ([(NOT_MEASURED, None, "Not measured")] if unmeasured else []) + [(OUT_OF_REACH, "/////", "Out of reach")]
    x = 0
    for fill, hatch, label in entries:
        key.add_patch(Rectangle((x, -.8), 3.2, 1.6, facecolor=fill, edgecolor=OUT_OF_REACH_LINES, lw=.4, hatch=hatch))
        key.text(x + 4.4, 0, label, va="center", fontsize=TICK_PT)
        x += 22


def angle(lo, hi):
    return ("%d° to %d°" % (lo, hi)).replace("-", "−")


def orientation_table(fig, data):
    """c: one row per combination of goal lift, pitch and yaw ranges; mean ± s.d. of the orientation error per
    distance shell and in all (bold: each column's largest mean)."""

    rows = orientation_rows(data)
    counts = sorted({row[6 + 4 * s] for row in rows for s in range(len(SHELL_NAMES))})
    fig.heading(3, 109, "c", "Final orientation error by goal orientation")
    step, top = 3.05, 10.4
    height = top + len(rows) * step + 1
    ax = fig.axes(3, 112, 173, height)
    ax.set(xlim=(0, 173), ylim=(height, 0))
    ax.axis("off")
    x_orient, x_dist = (12, 36, 60), (88, 111, 134, 157)
    per = ("%d reaches per cell" % counts[0]) if len(counts) == 1 else ("%d–%d reaches per cell" % (counts[0], counts[-1]))
    for (x0, x1), label in (((0, 72), "Goal orientation"), ((76, 169), "Mean ± s.d. (°), %s" % per)):
        ax.text((x0 + x1) / 2, .6, label, ha="center", va="top", fontsize=TICK_PT, fontweight="bold")
        ax.plot([x0, x1], [3.4, 3.4], color=PALE, lw=.5)
    for x, label in zip(x_orient + x_dist, ("Lift", "Pitch", "Yaw", *SHELL_NAMES, "All")):
        ax.text(x, 8.6, label, ha="center", va="bottom", fontsize=TICK_PT, fontweight="bold")
    ax.plot([0, 173], [9.4, 9.4], color=INK, lw=.6)
    means = np.array([[row[6 + 4 * s + 1] for s in range(4)] for row in rows], dtype=float)
    worst = np.nanmax(means, axis=0)
    per_lift, per_pitch = 9, 3
    for k, row in enumerate(rows):
        y = top + (k + .5) * step
        if k % per_lift == 0:
            ax.text(x_orient[0], top + (k + per_lift / 2) * step, angle(*row[0:2]), ha="center", va="center",
                    fontsize=TICK_PT)
            if k:
                ax.plot([0, 173], [top + k * step, top + k * step], color=GREY, lw=.45)
        if k % per_pitch == 0:
            ax.text(x_orient[1], top + (k + per_pitch / 2) * step, angle(*row[2:4]), ha="center", va="center",
                    fontsize=TICK_PT)
            if k % per_lift:
                ax.plot([24, 173], [top + k * step, top + k * step], color=PALE, lw=.35)
        ax.text(x_orient[2], y, angle(*row[4:6]), ha="center", va="center", fontsize=TICK_PT)
        for s, x in enumerate(x_dist):
            n, m, sd = row[6 + 4 * s:6 + 4 * s + 3]
            text = "–" if not n else ("%.2f" % m if np.isnan(sd) else "%.2f ± %.2f" % (m, sd))
            ax.text(x, y, text, ha="center", va="center", fontsize=TICK_PT,
                    fontweight="bold" if n and m == worst[s] else "normal")
    ax.plot([0, 173], [top + len(rows) * step, top + len(rows) * step], color=INK, lw=.6)
    return 112 + height


def draw():
    data = targets()
    table = cell_table(data)
    with matplotlib.style.context(style("rak-fig6-alt"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        fig.heading(3, 5.5, "a", "Final position error over TIAGo's reach")
        draw_render(fig.axes(3, 9, 102, 94), data, table)
        maps(fig, data, table)
        bottom = orientation_table(fig, data)
        assert bottom <= HEIGHT_MM - 1, bottom
        fig.save(NAME)
    exports("fig6_alt", data, table)
