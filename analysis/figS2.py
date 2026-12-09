"""Supplementary Fig. S2: joint loss and neuron loss in detail (extends Fig. 4 alt), in the style of the alternate main
figures; conditions and names as in Fig. 4 (alt).

a  the reaches of Fig. 4 (alt) a-c (RAK on the kinematic arm, 30 targets x kernel seeds 1-3, one joint failing at
   2 s, each target with its own pre-assigned joint): targets reached, by which joint failed
b  how far the failed joint still moved after 2 s, every reach (bar: median): a stopped servo holds it exactly;
   silencing its populations leaves a little drift
c  without neurons: every joint frozen in turn at 2 s on every one of the 30 targets (pose task). Bar: targets the
   remaining joints can still reach (damped least squares from the angles at 2 s and nearby starts). Points: targets
   reached by RAK's joint-share rule computed exactly (with the network's 0.3 s lag and share noise) and by DLS IK,
   each not told of the frozen joint (it keeps being handed a share) or told (left out)
d, e  the hand-pose estimate on the 30 held poses with 5-30% of the whole network's neurons silenced (three random
   silencing masks; each point the median over the 30 poses); line: intact. Log axes; band: the reach tolerance
f, g  closed-loop reaching on the 30 kinematic-arm targets, intact and with 10% of the whole network silenced (mask 1):
   every target's final error, lines pairing each target, bars the medians

``python3 -B -m analysis figure figS2`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host) prints it.
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker
import numpy as np

from .alt_style import GOAL, GOAL_FILL, MODEL, PALE, Page, style
from .fig4_alt import CONDITION, SEEDS, look
from .figures import (CONDITIONS, DATA, JL, JL_ASSIGN, RAK_RESULTS, TOL_DEG, TOL_MM, csvout, intact_rows, read)

NAME = "figS2_failure"
WIDTH_MM, HEIGHT_MM = 178, 162
JOINTS = range(7)
INTACT = MODEL["rak"][1]
SILENCED = "#6A3D9A"
MASKS = ((1, "o"), (2, "s"), (3, "^"))
TOLERANCE = (dict(fc=GOAL_FILL, ec=GOAL, lw=.6, ls=(0, (3, 1.3))), "Tolerance")
#: c's rules: run name, label, colour, marker, filled
RULES = (("cascade_lock", "RAK rule, not told", INTACT, "o", False),
         ("cascade_informed", "RAK rule, told", INTACT, "o", True),
         ("dls_lock", "DLS IK, not told", MODEL["dls_ik"][1], "D", False),
         ("dls_informed", "DLS IK, told", MODEL["dls_ik"][1], "D", True))
REACHABLE = dict(fc="#E4E8EA", ec=PALE, lw=.5)
#: d-g: label, log limits, ticks, tolerance, per-run field, per-target field
QUANTITY = (("Position error (mm)", (3, 1000), (3, 10, 30, 100, 300, 1000), TOL_MM, "position_median_mm", "position_mm"),
            ("Orientation error (°)", (.3, 300), (.3, 1, 3, 10, 30, 100, 300), TOL_DEG, "orientation_median_deg",
             "orientation_deg"))


def rule_look(colour, marker, filled, ms=3.0):
    return dict(color=colour, marker=marker, ms=ms, mfc=colour if filled else "white", mec=colour, mew=.7)


def mask_look(marker):
    return dict(ls="none", marker=marker, ms=2.8, mfc="white", mec=SILENCED, mew=.7, color=SILENCED)


def log_axis(ax, which):
    ylabel, limits, ticks, tolerance, _, _ = QUANTITY[which]
    ax.set_yscale("log")
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel(ylabel)
    ax.axhspan(limits[0], tolerance, color=GOAL_FILL, lw=0, zorder=0)
    ax.axhline(tolerance, color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)


def draw():
    data = {(c, s): JL[(c, s)]["rows"] for c in CONDITIONS for s in SEEDS}
    data.update({("intact", s): intact_rows(s) for s in SEEDS})
    audit = read(DATA / "sensitivity_metrics.json")
    whole = [r for r in audit["runs"] if len(r["lesion"]["classes"]) == 3]
    closed = read(DATA / "closed_loop_loss.json")
    assert closed["n_targets"] == 30 and closed["kernel_seed"] == 1 and closed["lesion_seed"] == 1
    targets = {name: sorted(closed[name]["per_target"], key=lambda r: r["target_index"]) for name in ("nominal", "lesion")}
    assert [r["target_index"] for r in targets["nominal"]] == [r["target_index"] for r in targets["lesion"]] == list(range(30))
    with matplotlib.style.context(style("rak-figS2"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        fig.key_row(11, [(look(c), CONDITION[c][0]) for c in CONDITION])
        by_joint = per_joint(fig, data)
        drift = movement(fig, data)
        joint_map = exact(fig)
        fig.key_row(115.5, [(dict(color=INTACT, lw=1.0, marker="o", ms=2.8, mfc=INTACT, mec=INTACT), "Intact")]
                    + [(mask_look(marker), "Silencing mask %d" % seed) for seed, marker in MASKS] + [TOLERANCE])
        estimate(fig, audit["baseline"], whole)
        reaching(fig, targets)
        fig.save(NAME)
    csvout("figS2_a_reached_by_joint.csv", ["condition", "failed_joint_one_based", "reaches", "reached"], by_joint)
    csvout("figS2_b_failed_joint_movement.csv", ["condition", "seed", "target_index", "movement_after_2s_deg"], drift)
    csvout("figS2_c_frozen_joint_without_neurons.csv", ["frozen_joint_one_based", "targets", "reachable"]
           + [name for name, *_ in RULES], joint_map)
    csvout("figS2_de_estimate_whole_network.csv", ["fraction_silenced", "mask_seed", "position_median_mm",
                                                   "orientation_median_deg"],
           [[0, "", audit["baseline"]["position_median_mm"], audit["baseline"]["orientation_median_deg"]]]
           + [[r["lesion"]["fraction"], r["lesion"]["lesion_seed"], r["position_median_mm"], r["orientation_median_deg"]]
              for r in sorted(whole, key=lambda r: (r["lesion"]["fraction"], r["lesion"]["lesion_seed"]))])
    csvout("figS2_fg_reaching_final_errors.csv", ["condition", "target_index", "reached", "final_position_error_mm",
                                                  "final_orientation_error_deg"],
           [[name, r["target_index"], int(r["reached"]), r["position_mm"], r["orientation_deg"]]
            for name in ("nominal", "lesion") for r in targets[name]])


def per_joint(fig, data):
    """a: targets reached of the reaches whose pre-assigned joint was k, per condition."""

    fig.heading(3, 5.5, "a", "Targets reached, by the joint that failed")
    ax = fig.axes(14, 17, 72, 30)
    out = []
    for i, c in enumerate(CONDITION):
        ys = []
        for k in JOINTS:
            rs = [r for s in SEEDS for r in data[(c, s)] if JL_ASSIGN[int(r["index"])] == k]
            ys.append(100 * np.mean([bool(r["reached"]) for r in rs]))
            out.append([c, k + 1, len(rs), sum(bool(r["reached"]) for r in rs)])
        ax.plot(np.arange(7) + (i - 1.5) * .12, ys, zorder=3, **look(c, lw=.7, ms=2.8))
    ax.set(xlim=(-.5, 6.5), xticks=list(JOINTS), xticklabels=[str(k + 1) for k in JOINTS], ylim=(0, 104),
           yticks=[0, 25, 50, 75, 100], xlabel="Failed joint (1 = shoulder)", ylabel="Targets reached (%)")
    return out


def movement(fig, data):
    """b: the failed joint's movement after the failure, every reach of each condition."""

    fig.heading(92, 5.5, "b", "Movement of the failed joint after 2 s")
    ax = fig.axes(103, 17, 73, 30)
    out = []
    for i, c in enumerate(CONDITIONS):
        rs = [(s, r) for s in SEEDS for r in data[(c, s)]]
        d = np.degrees([r["disabled_drift_rad"] for _, r in rs])
        jitter = np.random.default_rng(i).uniform(-.2, .2, len(d))
        _, colour, _, marker = CONDITION[c]
        ax.scatter(i + jitter, d, s=5, marker=marker, facecolors="white", edgecolors=colour, linewidths=.45, alpha=.8,
                   zorder=2)
        ax.plot([i - .3, i + .3], [np.median(d)] * 2, color=colour, lw=1.6, zorder=3, solid_capstyle="butt")
        out += [[c, s, int(r["index"]), float(x)] for (s, r), x in zip(rs, d)]
    ax.set(xlim=(-.6, 2.6), xticks=range(3), xticklabels=["Servo stopped", "Gain populations and\nsetpoint ring silenced",
                                                          "Correction populations\nsilenced"],
           ylim=(-.2, 5), ylabel="Movement (°)")
    ax.tick_params(axis="x", length=0)
    return out


def exact(fig):
    """c: without neurons, every joint frozen at 2 s on every target: reachable, and reached by each rule."""

    fig.heading(3, 62, "c", "Without neurons: every joint frozen in turn at 2 s, all 30 targets")
    fig.key_row(67, [(REACHABLE, "Reachable with the joint frozen")]
                + [(dict(ls="none", **rule_look(colour, marker, filled)), label)
                   for _, label, colour, marker, filled in RULES])
    jm = read(RAK_RESULTS / "joint_map" / "all.json")
    rs = [r for r in jm["rows"] if r["task"] == "pose" and r["onset_s"] == 2.0]
    ax = fig.axes(14, 72, 162, 24)
    out = []
    for k in JOINTS:
        mine = [r for r in rs if r["joint"] == k]
        assert sorted(r["index"] for r in mine) == list(range(30)), k
        reachable = sum(bool(r["reachability"]["reachable"]) for r in mine)
        ax.bar(k, reachable, width=.8, zorder=1, color=REACHABLE["fc"], ec=REACHABLE["ec"], lw=.5)
        counts = [sum(bool(r["rules"][name]["reached"]) for r in mine) for name, *_ in RULES]
        for n, ((_, _, colour, marker, filled), v) in enumerate(zip(RULES, counts)):
            ax.plot(k + (n - 1.5) * .16, v, ls="none", zorder=3, **rule_look(colour, marker, filled))
        out.append([k + 1, len(mine), reachable, *counts])
    ax.set(xlim=(-.6, 6.6), xticks=list(JOINTS), xticklabels=[str(k + 1) for k in JOINTS], ylim=(0, 30),
           yticks=[0, 10, 20, 30], xlabel="Frozen joint (1 = shoulder)", ylabel="Targets (of 30)")
    return out


def estimate(fig, base, whole):
    """d, e: hand-pose estimate error against the share of the whole network silenced, per mask."""

    fractions = sorted({float(r["lesion"]["fraction"]) for r in whole})
    for j, (letter, title) in enumerate((("d", "Estimate: position"), ("e", "Estimate: orientation"))):
        x = 3 + 44 * j
        fig.heading(x, 110, letter, title)
        ax = fig.axes(x + 11, 121, 31, 30)
        log_axis(ax, j)
        field = QUANTITY[j][4]
        ax.axhline(base[field], color=INTACT, lw=1.0, zorder=2)
        for n, (seed, marker) in enumerate(MASKS):
            mine = sorted((r for r in whole if int(r["lesion"]["lesion_seed"]) == seed), key=lambda r: r["lesion"]["fraction"])
            assert [float(r["lesion"]["fraction"]) for r in mine] == fractions, seed
            ax.plot([100 * f + (n - 1) * .7 for f in fractions], [r[field] for r in mine], zorder=3, **mask_look(marker))
        ax.set(xlim=(-1, 33), xticks=[0, 10, 20, 30], xlabel="Neurons silenced (%)")


def reaching(fig, targets):
    """f, g: every target's final error, intact and 10% of the whole network silenced, paired by target."""

    jitter = np.random.default_rng(32).uniform(-.09, .09, 30)
    labels = ["Intact\n%d/30" % sum(r["reached"] for r in targets["nominal"]),
              "10%% silenced\n%d/30" % sum(r["reached"] for r in targets["lesion"])]
    for j, (letter, title) in enumerate((("f", "Reach: final position"), ("g", "Reach: final orientation"))):
        x = 91 + 44 * j
        fig.heading(x, 110, letter, title)
        ax = fig.axes(x + 11, 121, 31, 30)
        log_axis(ax, j)
        field = QUANTITY[j][5]
        before = np.array([r[field] for r in targets["nominal"]])
        after = np.array([r[field] for r in targets["lesion"]])
        for dx, a, b in zip(jitter, before, after):
            ax.plot([dx, 1 + dx], [a, b], color=PALE, lw=.4, alpha=.7, zorder=1)
        for i, (values, colour, filled) in enumerate(((before, INTACT, True), (after, SILENCED, False))):
            ax.scatter(i + jitter, values, s=6, facecolors=colour if filled else "white", edgecolors=colour,
                       linewidths=.6, zorder=3)
            ax.plot([i - .25, i + .25], [np.median(values)] * 2, color=colour, lw=1.6, zorder=4, solid_capstyle="butt")
        ax.set(xlim=(-.55, 1.55), xticks=[0, 1], xticklabels=labels)
        ax.tick_params(axis="x", length=0)
