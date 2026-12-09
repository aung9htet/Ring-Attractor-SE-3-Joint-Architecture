"""Supplementary Fig. S3: the NEST step (extends Fig. 5 alt), in the style of the alternate main figures (Fig. 5 alt's colours per DoF).

RAK on TIAGo with 1 to 7 arm joints (30 targets each; 1-5 DoF asked for the hand position, 6 and 7 for the full pose),
run at NEST steps of 0.1, 0.2, 0.5 and 1 ms (``experiments/supplementary/resolution/``; NEST 3.10 built for this CPU).
a  targets reached
b  median final position error (% of the arm's reach; band: the 5% tolerance)
c  median final orientation error (6 and 7 DoF; band: the 5 degree tolerance)
d  compute time per second of reach (ms/s, log; band: real time or faster)
e  energy above idle (J/s, log)
The shaded step is the one Fig. 5 (alt) uses: the study picks the coarsest step at which every DoF reaches as well as
at 0.1 ms, and only 0.1 ms passes.

``python3 -B -m analysis figure figS3`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host) prints it.
"""
from __future__ import annotations

import os

import matplotlib
import matplotlib.ticker

from experiments.supplementary.resolution.study import SELECTED, load, rows

from .alt_style import GOAL, GOAL_FILL, Page, style
from .fig5_alt import DOF_COLOURS
from .figures import csvout

NAME = "figS3_nest_step"
WIDTH_MM, HEIGHT_MM = 178, 108
CHOSEN = dict(fc="#9AA5AB", ec="none", alpha=.28)       # over the bands, so both show
#: field, heading, y label, log, (limits), ticks, band top (tolerance or real time), pose DoFs only
PANELS = (("reached", "Targets reached", "Targets reached (of 30)", False, (0, 31), (0, 10, 20, 30), None, False),
          ("position_pct", "Final position error", "Median (% of reach)", False, (0, 11), (0, 2, 4, 6, 8, 10), 5.0, False),
          ("orientation_deg", "Final orientation error", "Median (°)", False, (0, 7), (0, 2, 4, 6), 5.0, True),
          ("ms_per_s", "Compute time", "Compute time (ms per s of reach)", True, (250, 6000),
           (300, 500, 1000, 2000, 5000), 1000.0, False),
          ("j_per_s_above", "Energy", "Energy above idle (J/s)", True, (12, 250), (20, 50, 100, 200), None, False))


def chosen_step():
    import yaml
    from rak_inference.model import settings
    if not os.path.exists(SELECTED):
        return None
    with open(SELECTED, encoding="utf-8") as stream:
        return float(settings(yaml.safe_load(stream)["selected"])["resolution_ms"])


def draw():
    plan = load()
    table = [r for r in rows() if r["config"] != "paper"]                 # the study only, one NEST version
    steps = sorted({r["resolution_ms"] for r in table})
    chosen = chosen_step()
    with matplotlib.style.context(style("rak-figS3"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        key = [(dict(color=DOF_COLOURS[n - 1], lw=1.2, marker="o", ms=2.6, mfc=DOF_COLOURS[n - 1],
                     mec=DOF_COLOURS[n - 1]), "%d DoF" % n) for n in plan["dofs"]]
        key.append((dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Tolerance (b, c); real time or faster (d)"))
        if chosen is not None:
            key.append((CHOSEN, "Step used in Fig. 5"))
        fig.key_row(11, key, handle=4.5, gap=3.6)
        places = [(3, 5.5, 44), (62, 5.5, 44), (121, 5.5, 44), (3, 62, 72), (92, 62, 72)]
        for letter, (x, y, w), (field, title, ylabel, log, limits, ticks, band, pose_only) in zip("abcde", places, PANELS):
            fig.heading(x, y, letter, title)
            ax = fig.axes(x + 11, y + (11.5 if y < 10 else 5), w, 31 if y < 10 else 33)
            if chosen is not None:
                ax.axvspan(chosen / 1.17, chosen * 1.17, color=CHOSEN["fc"], alpha=CHOSEN["alpha"], lw=0, zorder=.5)
            if band is not None:
                ax.axhspan(limits[0], band, color=GOAL_FILL, lw=0, zorder=0)
                ax.axhline(band, color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)
            for n in plan["dofs"]:
                mine = sorted((r for r in table if r["dof"] == n), key=lambda r: r["resolution_ms"])
                if not mine or (pose_only and mine[0]["task"] != "pose"):
                    continue
                colour = DOF_COLOURS[n - 1]
                ax.plot([r["resolution_ms"] for r in mine], [r[field] for r in mine], color=colour, lw=1.0,
                        marker="o", ms=2.4, mfc=colour, mec="white", mew=.4, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(.08, 1.25)
            ax.set_xticks(steps)
            ax.set_xticklabels(["%g" % s for s in steps])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if log:
                ax.set_yscale("log")
            ax.set_ylim(limits)
            ax.set_yticks(ticks)
            ax.set_yticklabels(["%g" % t for t in ticks])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set(xlabel="NEST step (ms)", ylabel=ylabel)
        fig.save(NAME)
    keys = ["config", "resolution_ms", "dof", "task", "reaches", "reached", "position_pct", "orientation_deg", "ms_per_s",
            "ms_per_tick", "j_per_s_above", "j_per_s_total", "resources"]
    csvout("figS3_nest_step.csv", keys, [[r[k] for k in keys] for r in sorted(table, key=lambda r: (r["dof"],
                                                                                                     r["resolution_ms"]))])
