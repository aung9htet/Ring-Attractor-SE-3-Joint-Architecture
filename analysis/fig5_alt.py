"""Fig. 5 (alternate): the RAK model on four robots, and what it costs to run; in the style of Figs. 1-4 (alt). The graphs
of Fig. 6 (``analysis/fig6.py``), with b redrawn as Fig. 3 (alt) c.

a     each robot's set-up (``robots/<robot>/setup.png``), with its arm and simulator
b     the RAK model's final pose error on each robot's 30 targets, one panel per robot, as Fig. 3 (alt) c: position (mm)
      against orientation (degrees); inside the box (5% of the arm's reach and 5 degrees) = reached
c     the RAK model on TIAGo with 1 to 7 arm joints (CPU). Left, energy: J/s with the baseline included over idle
      (2 s) -> reach (25 s of reach time) -> idle (2 s), median over the 30 reaches (fig6.power_trace); the key gives
      each run's J/s above idle and its multiple of 1 DoF's. Right, compute time per second of reach time (ms/s; dotted:
      1000 ms/s, real time), the key each run's ms/s and its multiple of 1 DoF's
d     every model on TIAGo's 7-joint arm, the same two graphs (log axes); a SpiNNaker2 run is added (dashed) when it is
      there

Data as Fig. 6 (``analysis/fig6.py``): TIAGo's run is the paper's Gazebo run, the other robots' runs are in
``results/robots/``, the energy runs in ``results/energy/`` (the RAK model's: the resolution study's selected runs).
Units: ``experiments/energy/metrics.py``.

``python3 -B -m analysis figure fig5_alt`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host)
prints it to PDF and PNG.
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
import numpy as np
from matplotlib.patches import Rectangle

from .alt_style import GOAL, GOAL_FILL, GREY, MODEL, NOTE_PT, TICK_PT, Page, style
from .common import REPO
from .fig6 import (ENERGY_DATA, PICTURES, ROBOTS, TICK_S, TOL_FRAC, energy_curve, power_trace, reach_radius_mm,
                   run_metric, run_rows)
from .figures import csvout

NAME = "fig5_robots_alt"
WIDTH_MM, HEIGHT_MM = 178, 221
TOL_DEG = 5.0
#: per robot: name, arm, simulator (the order of fig6.ROBOTS)
ROBOT = {"tiago": ("TIAGo", "7 DoF arm", "Gazebo"), "kangaroo": ("Kangaroo", "4 DoF left arm", "MuJoCo"),
         "franka": ("Franka Research 3", "7 DoF arm", "Gazebo"), "ur5e": ("UR5e", "6 DoF arm", "Gazebo")}
RAK = MODEL["rak"]
#: the models of e, with their energy runs: (model key, energy-run controller, device, label)
ENERGY = (("rak", "rak", "cpu", "RAK"), ("rak", "rak", "spinnaker2", "RAK (SpiNNaker2)"),
          ("dls_ik", "dls_ik", "cpu", "DLS IK"), ("ccd_ik", "ccd_ik", "cpu", "CCD IK"),
          ("mpc_nn_dynamics", "mpc_nn_dynamics", "cpu", "NN dynamics + MPC"), ("pets", "pets", "cpu", "PETS"))
#: TIAGo with 1..7 arm joints: viridis from light green (1) to dark violet (7), ordered and colour-blind safe, each
#: dark enough to print
DOF_COLOURS = ("#9BD93C", "#48C16E", "#1FA188", "#277E8E", "#375B8D", "#46327E", "#440154")


def runs():
    """Each robot's 30 reaches and its arm's reach (mm); every run must be complete."""

    out = {}
    for key, _, chain, pattern, _ in ROBOTS:
        rows, radius = run_rows(pattern), reach_radius_mm(chain, pattern)
        assert rows is not None and radius is not None, key
        out[key] = (rows, radius)
    return out


def setups(fig):
    """a: the four set-up pictures, each named with its arm and simulator."""

    fig.heading(3, 5.5, "a", "Robots")
    width, gap = 41.6, 2.2
    for j, (key, *_rest) in enumerate(ROBOTS):
        ax = fig.axes(3 + j * (width + gap), 9, width, width * .75)
        ax.imshow(matplotlib.pyplot.imread(str(REPO / "robots" / PICTURES[key] / "setup.png")))
        ax.axis("off")
        name, arm, simulator = ROBOT[key]
        x = 3 + j * (width + gap) + width / 2
        fig.text(x, 9 + width * .75 + 3.6, name, ha="center", va="baseline", fontsize=TICK_PT + .4, fontweight="bold")
        fig.text(x, 9 + width * .75 + 6.8, "%s, %s" % (arm, simulator), ha="center", va="baseline", fontsize=TICK_PT,
                 color=GREY)


def final_errors(fig, data):
    """b: every target's final pose error, one panel per robot; inside the box = reached."""

    fig.heading(3, 54.5, "b", "Final pose error on each robot")
    xmax = max(r["final_error_reach"] * radius for rows, radius in data.values() for r in rows) * 1.06
    ymax = max(r["final_error_deg"] for rows, _ in data.values() for r in rows) * 1.08
    width, gap, out = 36.5, 5.0, []
    for j, (key, (rows, radius)) in enumerate(data.items()):
        tol_mm = TOL_FRAC * radius
        ax = fig.axes(14 + j * (width + gap), 62, width, 28)
        ax.add_patch(Rectangle((0, 0), tol_mm, TOL_DEG, fc=GOAL_FILL, ec="none", zorder=0))
        ax.plot([tol_mm, tol_mm, 0], [0, TOL_DEG, TOL_DEG], color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)
        ax.text(.8, TOL_DEG + .35, "Tolerance", ha="left", va="bottom", fontsize=NOTE_PT + .3, color=GOAL)
        x = np.array([r["final_error_reach"] for r in rows]) * radius
        y = np.array([r["final_error_deg"] for r in rows])
        ax.scatter(x, y, s=10, marker="o", facecolors=RAK[1], edgecolors=RAK[1], linewidths=.65, zorder=3, clip_on=False)
        ax.text(.5, 1.05, ROBOT[key][0], transform=ax.transAxes, ha="center", va="bottom", fontsize=TICK_PT + .4,
                fontweight="bold")
        ax.set(xlim=(0, xmax), ylim=(0, ymax), xticks=[0, round(tol_mm, 1), 80], yticks=[0, TOL_DEG, 10])
        ax.set_xticklabels(["0", "%.1f" % tol_mm, "80"])
        if j == 0:
            ax.set_ylabel("Final orientation error (°)")
            ax.set_yticklabels(["0", "5", "10"])
        else:
            ax.tick_params(labelleft=False)
        out += [[key, int(r["index"]), a, b, tol_mm, int(bool(r["reached"]))] for r, a, b in zip(rows, x, y)]
    fig.text(14 + (4 * width + 3 * gap) / 2, 98, "Final position error (mm)", ha="center", va="baseline")
    return out


def phases(ax, end):
    """Dashed lines where the reach starts and ends (idle before and after; the caption says so)."""

    for x in (0.0, end):
        ax.axvline(x, color=GREY, lw=.6, ls=(0, (3, 2)), zorder=1)


def log_ticks(ax, low, high, ticks):
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


REAL_TIME_KEY = (dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Real time or faster")


def trace_pair(fig, y, series, log_energy):
    """Energy (idle -> reach -> idle) and compute time over the reach for ``series``: (controller, n, device, label,
    line properties). Compute time at or under 1000 ms/s (real time) is shaded, as the tolerance is in Figs. 3 and 4
    (alt). Returns each drawn run's J/s above idle and ms/s (for the caption and the panel data)."""

    energy, compute = fig.axes(14, y, 72, 32), fig.axes(104, y, 72, 32)
    out, end = [], 25.0
    every = max(1, int(round(5.0 / TICK_S)))
    for controller, n, device, label, look in series:
        trace = power_trace(controller, n, device)
        curve = energy_curve(controller, n, "ms_per_s", device)
        ms = run_metric(controller, n, device, "ms_per_s")
        if trace is None or curve is None or ms is None:
            continue
        times, values, above, end = trace
        times = np.asarray(times)
        times_ms, values_ms = (np.asarray(v) for v in curve)
        marked = "marker" in look
        energy.plot(times, values, zorder=3, **look,
                    **(dict(markevery=list(range(int(np.searchsorted(times, 0)) + every // 2, len(times), every))) if marked else {}))
        compute.plot(times_ms, values_ms, zorder=3, **look,
                     **(dict(markevery=list(range(every // 2, len(times_ms), every))) if marked else {}))
        out.append([controller, device, n, label, above, ms])
    energy.set(xlabel="Time from reach start (s)", ylabel="Energy per second (J/s)")
    if log_energy:
        log_ticks(energy, 10, 3000, [10, 100, 1000])
    else:
        energy.set_ylim(0, 400)
        energy.set_yticks([0, 100, 200, 300, 400])
    energy.set_xlim(-2, end + 2)
    phases(energy, end)
    low, high, ticks = (5, 100000, [10, 100, 1000, 10000, 100000]) if log_energy else (400, 10000, [500, 1000, 2000, 5000, 10000])
    compute.set(xlim=(0, end), xlabel="Reach time (s)", ylabel="Compute time (ms/s)")
    log_ticks(compute, low, high, ticks)
    compute.axhspan(low, 1000, color=GOAL_FILL, lw=0, zorder=0)
    compute.axhline(1000, color=GOAL, lw=.8, ls=(0, (3, 1.3)), zorder=1)
    return out


def by_dof(fig):
    """c: the RAK model on TIAGo with 1-7 arm joints, one colour each (light = few joints, dark = many)."""

    fig.heading(3, 107, "c", "RAK on TIAGo, 1 to 7 arm joints")
    series = [("rak", n, device, "%d DoF" % n + ("" if device == "cpu" else ", SpiNNaker2"),
               dict(color=DOF_COLOURS[n - 1], lw=1.25, ls="-" if device == "cpu" else "--"))
              for n in range(1, 8) for device in ("cpu", "spinnaker2")]
    out = trace_pair(fig, 119, series, False)
    fig.key_row(113.5, [(dict(color=DOF_COLOURS[n - 1], lw=1.25), "%d DoF" % n) for n in range(1, 8)] + [REAL_TIME_KEY],
                handle=4.5, gap=3.6)
    return out


def every_model(fig):
    """d: every model on TIAGo's 7-joint arm, in its Fig. 1 (alt) look."""

    fig.heading(3, 166, "d", "Every model on TIAGo, 7 DoF arm")
    series, keys = [], []
    for model, controller, device, label in ENERGY:
        _, colour, line, marker = MODEL[model]
        look = dict(color=colour, ls=line if device == "cpu" else "--", lw=1.15, marker=marker, ms=3.0, mec=colour,
                    mew=.6, mfc=colour if model == "rak" and device == "cpu" or marker in "x+" else "white")
        series.append((controller, 7, device, label, look))
    out = trace_pair(fig, 178, series, True)
    drawn = {(c, d) for c, d, *_ in out}
    keys = [(dict(s[4], ms=2.6), s[3]) for s in series if (s[0], s[2]) in drawn]
    fig.key_row(172.5, keys + [REAL_TIME_KEY])
    return out


def draw():
    data = runs()
    with matplotlib.style.context(style("rak-fig5-alt"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        setups(fig)
        errors = final_errors(fig, data)
        ENERGY_DATA.clear()
        runs_c = by_dof(fig)
        runs_d = every_model(fig)
        fig.save(NAME)
    csvout("fig5_alt_b_final_errors.csv", ["robot", "target_index", "final_position_error_mm",
                                           "final_orientation_error_deg", "position_tolerance_mm", "reached"], errors)
    csvout("fig5_alt_cd_runs.csv", ["controller", "device", "dof", "label", "energy_above_idle_j_per_s",
                                    "compute_time_ms_per_s"], runs_c + runs_d)
    csvout("fig5_alt_cd_energy.csv", ["controller", "device", "dof", "quantity", "resources", "time_s", "value"],
           ENERGY_DATA)
