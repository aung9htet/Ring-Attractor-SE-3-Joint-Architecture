"""Fig. 2 (alternate): forward kinematics in spiking populations, in the style of Fig. 1 (alt).

a-c  the recorded forward replay: one joint's ring, the hand-position sheet and the hand position decoded from it
d    held-pose error on 12 arms (30 poses each)
e-f  the error while the arm moves, without and with predictive encoding: in time on one path at 1 rad/s, and by
     speed (mean +- s.d. over the moving samples of each replayed path)

``python3 -B -m analysis figure fig2_alt`` (model image) draws the SVG; ``python3 -B -m analysis alt_pdf`` (host,
Chrome and Poppler, standard library only) prints it to PDF and PNG, as for Fig. 1, so both use the same typeface.
Reads ``illustrative_activity.npz`` (``analysis activity``), ``common_path_traces.npz`` (``analysis derive``),
RAK ``held_pose/summary.json`` and the seed-1 kinematic reach to target 0 (its goal).
"""
from __future__ import annotations

import hashlib

import matplotlib
import numpy as np

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from benchmark.geometry.chains import workspace  # noqa: E402
from rak_training.model.neurons.ring_layout import RingMap  # noqa: E402

from .alt_style import GOAL, GREY, INK, MODEL, NOTE_PT, PALE, STATE, TICK_PT, Page, style  # noqa: E402
from .common import DATA, HASHES, RAK, ensure_dirs, read, relative  # noqa: E402
from .figures import CHAIN, TOL_MM, csvout, rows  # noqa: E402

NAME = "fig2_representation_alt"
WIDTH_MM, HEIGHT_MM = 178, 176
WITHOUT, WITH = MODEL["rak"][1], MODEL["rak_pe"][1]      # RAK without and with predictive encoding, as in Fig. 1 (alt) a
SYNTHETIC = "#8C959A"
SPIKES = LinearSegmentedColormap.from_list("spikes", ["#FFFFFF", "#A9CFD0", STATE])
TIME = LinearSegmentedColormap.from_list("time", ["#B9DCDD", STATE, "#0E2B2E"])


def npz(path):
    HASHES[relative(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(path)


def draw():
    ensure_dirs()
    with matplotlib.style.context(style("rak-fig2-alt"), after_reset=True):
        fig = Page(WIDTH_MM, HEIGHT_MM)
        act = npz(DATA / "illustrative_activity.npz")
        traces = npz(DATA / "common_path_traces.npz")
        goal_row = [r for r in rows("reach", seed=1) if r["index"] == 0][0]   # the replay follows this reach
        goal_p = np.asarray(goal_row["goal_position"], float)
        replay = joint_ring(fig, act, goal_row)
        sheet = position_sheet(fig, act, goal_p)
        replay += [decoded(fig, act, goal_p)]
        held = held_pose(fig)
        moving = in_time(fig, traces), by_speed(fig, traces, held["tiago7"])
        fig.save(NAME)
    export(act, replay, sheet, held, moving)


def joint_ring(fig, act, goal_row):
    """a: joint 4's ring during the replay, with the supplied angle, the decoded bump centre and the goal's angle."""

    t = act["t"]
    fig.heading(3, 5.5, "a", "Joint-state ring")
    ax = fig.axes(15, 11, 50, 39)
    im = ax.imshow(act["ring_counts"][:, 3, :].T, aspect="auto", origin="lower", extent=[t[0], t[-1], 0, 200], cmap=SPIKES,
                   vmin=0, vmax=5, interpolation="nearest", rasterized=True)
    mapping = RingMap.for_joint(CHAIN.joints[3], 200)
    for edge in mapping.arc:
        ax.axhline(edge, color=PALE, lw=.6, ls=":")
    centre = np.array([mapping.position(a) if np.isfinite(a) else np.nan for a in act["held"][:, 3]])
    goal_index = mapping.position(goal_row["final_q"][3])
    ax.axhline(goal_index, color=GOAL, lw=.9, ls=(0, (4, 1.6)))
    ax.plot(t, act["ring_target"][:, 3], color=INK, lw=.8)
    every = slice(0, len(t), 10)
    ax.plot(t[every], centre[every], ls="none", marker="o", ms=2.4, mfc="white", mec=INK, mew=.55)
    ax.plot(8, goal_index, marker="*", ms=6.5, color=GOAL, mec="white", mew=.35, clip_on=False, zorder=6)
    ax.set(xlim=(0, 8), ylim=(0, 200), yticks=[0, 50, 100, 150, 200], xlabel="Replay time (s)", ylabel="Joint 4 ring neuron")
    ax.legend(handles=[Line2D([], [], color=INK, lw=.8, label="Supplied angle"),
                       Line2D([], [], ls="none", marker="o", ms=2.4, mfc="white", mec=INK, mew=.55, label="Decoded bump centre"),
                       Line2D([], [], color=GOAL, lw=.9, ls=(0, (4, 1.6)), marker="*", ms=5, mec="white", mew=.3,
                              label="Angle at the goal")],
              loc="lower left", bbox_to_anchor=(0, .17), borderaxespad=.3)
    bar = fig.fig.colorbar(im, cax=fig.axes(67, 11, 1.6, 39), ticks=[0, 5])
    bar.outline.set_linewidth(.5)
    bar.ax.tick_params(labelsize=TICK_PT, length=1.8, width=.5, pad=1.2)
    bar.set_label("Spikes per 50 ms", fontsize=NOTE_PT, labelpad=1)
    return [t, act["ring_target"][:, 3], centre, np.full(len(t), goal_index)]


def position_sheet(fig, act, goal_p):
    """b: every spike of the xz sheet over the replay, in sheet coordinates against time, with its mean every 0.5 s."""

    t = act["t"]
    space = workspace(CHAIN)
    goal_xz = space.scaled(goal_p)[[0, 2]]
    start_xz = space.scaled(act["true_position"][0])[[0, 2]]
    places = act["sheet_places"]                                    # sheet coordinates (x, z) of each neuron
    tick, neuron = np.nonzero(act["sheet_counts"][:, 1] > 0)        # at most one spike per neuron per 50 ms bin
    spike_t, spike_xz = t[tick], places[neuron]
    jitter = np.random.default_rng(0).uniform(-.025, .025, spike_xz.shape)   # within the neuron's 0.05-wide cell
    edges = np.arange(0, 8.001, .5)
    trail = np.array([spike_xz[(spike_t >= a) & (spike_t < b)].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    trail_t = .5 * (edges[:-1] + edges[1:])

    fig.heading(82, 5.5, "b", "Hand-position sheet (xz)")
    ax = fig.axes(74, 2, 106, 62, projection="3d", computed_zorder=False)
    sx, sz = (spike_xz + jitter).T
    ax.scatter(spike_t, sx, sz, c=spike_t, cmap=TIME, vmin=0, vmax=8, s=.7, lw=0, alpha=.32, depthshade=False,
               rasterized=True)
    ax.plot(trail_t, trail[:, 0], trail[:, 1], color=INK, lw=.6, zorder=6)
    ax.scatter(trail_t, trail[:, 0], trail[:, 1], c=trail_t, cmap=TIME, vmin=0, vmax=8, s=11, edgecolors="white", lw=.45,
               depthshade=False, zorder=7)
    ax.plot([0, 8], [goal_xz[0]] * 2, [goal_xz[1]] * 2, color=GOAL, lw=1.1, ls=(0, (4, 1.6)), zorder=8)
    ax.scatter([8], [goal_xz[0]], [goal_xz[1]], marker="*", s=60, color=GOAL, edgecolors="white", lw=.35,
               depthshade=False, zorder=9)
    ax.scatter([0], [start_xz[0]], [start_xz[1]], marker="o", s=13, facecolors="white", edgecolors=INK, lw=.7,
               depthshade=False, zorder=9)
    lo = np.percentile(spike_xz, .5, axis=0) - .03
    hi = np.percentile(spike_xz, 99.5, axis=0) + .03
    ax.set(xlim=(-.3, 8), ylim=(lo[0], hi[0]), zlim=(lo[1], hi[1]))     # from -0.3 s, so the start marker is whole
    ax.set_box_aspect((2.5, 1.1, 1.0), zoom=1.36)
    ax.set_proj_type("ortho")
    ax.view_init(elev=20, azim=-58)
    ax.set_xlabel("Replay time (s)", labelpad=-5)
    ax.set_ylabel("x / reach", labelpad=-6)
    ax.set_zlabel("z / reach", labelpad=-6)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.locator_params(axis="y", nbins=3)
    ax.locator_params(axis="z", nbins=3)
    ax.tick_params(labelsize=TICK_PT - .2, pad=-2.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#F7F8F8")
        axis.pane.set_edgecolor("#D5DADC")
        axis.line.set_color(GREY)
        axis.line.set_linewidth(.6)
        axis._axinfo["grid"].update(color="#E4E7E8", linewidth=.4)
    ax.text(0, start_xz[0], start_xz[1] + .05, "Start", fontsize=NOTE_PT, ha="center", zorder=10)
    ax.text(8.3, goal_xz[0], goal_xz[1], "Goal", fontsize=NOTE_PT, color=GOAL, ha="left", va="center", zorder=10)
    return {"spike_t": spike_t, "neuron": neuron, "spike_xz": spike_xz, "trail_t": trail_t, "trail": trail,
            "goal_xz": goal_xz}


def decoded(fig, act, goal_p):
    """c: the hand's distance to the goal, from the supplied joints and decoded from the sheets."""

    t = act["t"]
    true = 1000 * np.linalg.norm(act["true_position"] - goal_p, axis=1)
    read_out = 1000 * np.linalg.norm(act["decoded_position"] - goal_p, axis=1)
    fig.heading(3, 66.5, "c", "Decoded hand position")
    ax = fig.axes(15, 72, 50, 36)
    ax.axhline(TOL_MM, color=GOAL, lw=.8, ls=(0, (4, 1.6)))
    ax.text(.15, TOL_MM + 3, "Tolerance %.1f mm" % TOL_MM, fontsize=NOTE_PT, color=GOAL, va="bottom")
    ax.plot(t, true, color=INK, lw=1.0, label="From supplied joints")
    ax.plot(t, read_out, color=STATE, lw=.8, label="Decoded from the sheets")
    ax.set(xlim=(0, 8), ylim=(0, 210), yticks=[0, 50, 100, 150, 200], xlabel="Replay time (s)",
           ylabel="Hand distance to goal (mm)")
    ax.legend(loc="upper right", borderaxespad=.2)
    return [true, read_out]


def held_pose(fig):
    """d: held-pose error against the number of joints used, mean +- s.d. over 30 poses, on both arm families."""

    arms = read(RAK / "held_pose" / "summary.json")["arms"]
    fig.heading(82, 66.5, "d", "Held-pose error")
    out = {}
    for j, (field, scale, label, top) in enumerate((("orientation_error_deg", 1, "Orientation error (°)", 2),
                                                     ("position_error_reach", 100, "Position error (% reach)", 2.5))):
        ax = fig.axes(94 + j * 45, 72, 34, 36)
        for family, marker, colour, dx, name in (("generic", "o", SYNTHETIC, -.13, "Synthetic arm"),
                                                 ("tiago", "s", STATE, .13, "TIAGo arm")):
            for k in range(2, 8):
                values = np.asarray(arms[family + str(k)][field], float) * scale
                out.setdefault(family + str(k), {})[field] = (values.mean(), values.std(ddof=1), len(values))
            mean = [out[family + str(k)][field][0] for k in range(2, 8)]
            sd = [out[family + str(k)][field][1] for k in range(2, 8)]
            ax.errorbar(np.arange(2, 8) + dx, mean, yerr=sd, ls="none", marker=marker, ms=3, color=colour,
                        mec=colour, mfc=colour if family == "tiago" else "white", mew=.7, elinewidth=.7, capsize=1.4,
                        capthick=.7, label=name)
        ax.set(xlim=(1.5, 7.5), xticks=range(2, 8), ylim=(0, top), ylabel=label, xlabel="Joints used")
        if j == 0:
            ax.legend(loc="upper left", borderaxespad=.2, handletextpad=.3)
    return out


def in_time(fig, traces):
    """e: hand-orientation error on one replayed path at a peak joint speed of 1 rad/s, without and with prediction."""

    t = traces["common1_t_s"]
    fig.heading(3, 120.5, "e", "Error over time")
    strip = fig.axes(15, 126, 98, 7)
    strip.fill_between(t, 0, traces["common1_speed_rad_s"], color="#D3D8DB", lw=0)
    strip.set(xlim=(t[0], t[-1]), ylim=(0, 1.1), yticks=[0, 1])
    strip.set_ylabel("Speed\n(rad s⁻¹)", fontsize=NOTE_PT, labelpad=5.5)
    strip.tick_params(labelbottom=False)
    ax = fig.axes(15, 135.5, 98, 30)
    ax.plot(t, traces["common1_plain_orientation_deg"], color=WITHOUT, lw=.65)
    ax.plot(t, traces["common1_lead_orientation_deg"], color=WITH, lw=.65)
    ax.set(xlim=(t[0], t[-1]), ylim=(0, 24), yticks=[0, 5, 10, 15, 20], xlabel="Time on the replayed path (s)",
           ylabel="Orientation error (°)")
    return list(zip(t, traces["common1_speed_rad_s"], traces["common1_plain_orientation_deg"],
                    traces["common1_lead_orientation_deg"]))


def by_speed(fig, traces, held):
    """f: the same path at three peak speeds, mean +- s.d. over the samples while the arm moves; held pose for reference."""

    fig.heading(126, 120.5, "f", "Error by speed")
    ax = fig.axes(137, 135.5, 38, 30)
    held_mean = held["orientation_error_deg"][0]
    ax.axhline(held_mean, color=GREY, lw=.7, ls=":")
    out = []
    for i, (speed, peak) in enumerate((("025", .25), ("05", .5), ("1", 1.))):
        moving = traces["common%s_moving" % speed].astype(bool)
        for key, colour, marker, dx in (("plain", WITHOUT, "o", -.14), ("lead", WITH, "^", .14)):
            values = traces["common%s_%s_orientation_deg" % (speed, key)][moving]
            values = values[np.isfinite(values)]
            mean, sd = values.mean(), values.std(ddof=1)
            ax.errorbar(i + dx, mean, yerr=sd, ls="none", marker=marker, ms=3.4, color=colour, mec=colour, mfc=colour,
                        elinewidth=.75, capsize=1.6, capthick=.75)
            out.append([peak, key, len(values), mean, sd])
    ax.set(xlim=(-.5, 2.5), xticks=range(3), xticklabels=["0.25", "0.5", "1"], ylim=(0, 24), yticks=[0, 5, 10, 15, 20],
           xlabel="Peak joint speed (rad s⁻¹)", ylabel="Orientation error (°)")
    # one key for e and f, in the space above f
    ax.legend(handles=[Line2D([], [], color=WITHOUT, lw=.8, marker="o", ms=3, label="Without predictive encoding"),
                       Line2D([], [], color=WITH, lw=.8, marker="^", ms=3, label="With predictive encoding"),
                       Line2D([], [], color=GREY, lw=.7, ls=":", label="Held pose (TIAGo, 7 joints)")],
              loc="lower left", bbox_to_anchor=(-.32, 1.02), borderaxespad=0, handlelength=1.6, labelspacing=.35)
    return out


def export(act, replay, sheet, held, moving):
    t, supplied, centre, goal_index, (true, read_out) = replay
    csvout("fig2_alt_a_c_replay.csv", ["time_s", "supplied_joint4_index", "decoded_joint4_centre_index", "joint4_goal_index",
                                       "true_distance_to_goal_mm", "decoded_distance_to_goal_mm"],
           zip(t, supplied, centre, goal_index, true, read_out))
    csvout("fig2_alt_b_sheet_spikes_xz.csv", ["time_s", "neuron", "x_scaled", "z_scaled"],
           zip(sheet["spike_t"], sheet["neuron"], *sheet["spike_xz"].T))
    csvout("fig2_alt_b_sheet_mean_xz.csv", ["window_mid_s", "mean_x_scaled", "mean_z_scaled"],
           zip(sheet["trail_t"], *sheet["trail"].T))
    csvout("fig2_alt_d_held_pose.csv", ["arm", "poses", "orientation_error_deg_mean", "orientation_error_deg_sd",
                                        "position_error_percent_reach_mean", "position_error_percent_reach_sd"],
           [[arm, v["orientation_error_deg"][2], *v["orientation_error_deg"][:2], *v["position_error_reach"][:2]]
            for arm, v in held.items()])
    csvout("fig2_alt_e_trace_1rad_s.csv", ["time_s", "joint_speed_rad_s", "without_orientation_error_deg",
                                           "with_orientation_error_deg"], moving[0])
    csvout("fig2_alt_f_by_speed.csv", ["peak_joint_speed_rad_s", "predictive_encoding", "moving_samples",
                                       "orientation_error_deg_mean", "orientation_error_deg_sd"],
           [[s, "with" if k == "lead" else "without", n, m, sd] for s, k, n, m, sd in moving[1]])
