"""Fig. 6: the same RAK experiment on four robots.

Rows:

* **a** (top): each robot's set-up, one picture per robot from ``robot_comparison/setups/<robot>.png`` (a framed
  placeholder until the picture is there);
* **b**: the reaches. For every robot, the final hand-to-goal distance of each of its 30 reaches (dots), median with
  capped interquartile whiskers, its success limit (5% of its arm's reach, dotted) and targets reached (numbers on
  top). TIAGo is the paper's run (``results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json``); the others
  come from ``kangaroo_rak/``, ``franka_rak/`` and ``ur5e_rak/``. A run not finished yet is drawn as "not run yet".
  Every arm is asked for the full pose (orientation and position), Kangaroo's four-joint arm too;
* **c**: the RAK model on TIAGo 1-7 DoF, **d**: every controller on TIAGo 7-DoF (the RAK model on the CPU and on
  SpiNNaker2 when run): energy per second (J/s, baseline included) over idle (2 s) -> reach (25 s of reach time,
  shaded, never ended early) -> idle (2 s), median over the reaches (``power_trace``). The legends give J/s above idle
  per second of reach time, and in c its multiple of 1 DoF's. CPU solid, SpiNNaker2 dashed;
* **e**: the same runs: compute time per second of reach time (ms/s; dotted: 1000 ms/s, real time).
  Units and their definitions: ``rak_energy_efficiency_benchmark/metrics.py``, the same for every device.

Writes ``robot_comparison/figures/fig6_robots.{pdf,svg,png}`` and the panel data
``fig6b_reaches.csv`` and ``fig6cde_energy.csv`` (each curve with the resources it was measured on).
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIGURES = os.path.join(HERE, "figures")
SETUPS = os.path.join(HERE, "setups")
WIDTH = 178 / 25.4
TOL_FRAC = 0.05
#: key, label, chain, the run's files (glob, relative to the repo; shards put together), colour
ROBOTS = [
    ("tiago", "TIAGo\n7-DoF, Gazebo", "tiago7", "results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json", "#3A3F44"),
    ("kangaroo", "Kangaroo (left arm)\n4-DoF, MuJoCo", "kangaroo_left4", "kangaroo_rak/results/mujoco_left*.json", "#B35806"),
    ("franka", "Franka Research 3\n7-DoF, Gazebo", "fr3", "franka_rak/results/gazebo*.json", "#2166AC"),
    ("ur5e", "UR5e\n6-DoF, Gazebo", "ur5e", "ur5e_rak/results/gazebo*.json", "#1B7837"),
]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "robot-comparison",
})


def run_rows(pattern: str) -> Optional[List[Dict[str, Any]]]:
    """Every reach of one run (its shards put together); None unless all 30 targets are there."""

    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(REPO, pattern))):
        if os.path.basename(path) == "summary.json" or not re.search(r"(_shard\d+of\d+)?\.json$", path):
            continue
        with open(path, encoding="utf-8") as stream:
            rows += json.load(stream)["rows"]
    rows.sort(key=lambda r: r["index"])
    return rows if [r["index"] for r in rows] == list(range(30)) else None


def reach_radius_mm(chain_name: str, pattern: str) -> Optional[float]:
    """The arm's reach (mm): from the robot's own folder (each registers its arm), else from the run file."""

    try:
        if chain_name.startswith("kangaroo"):
            import kangaroo_rak  # noqa: F401
        elif chain_name == "fr3":
            import franka_rak  # noqa: F401
        elif chain_name == "ur5e":
            import ur5e_rak  # noqa: F401
        from reaching_benchmark.geometry.chains import get_chain, workspace
        return 1000.0 * workspace(get_chain(chain_name)).radius
    except Exception:  # noqa: BLE001  (a robot folder not there yet)
        return None


ENERGY = os.path.join(REPO, "rak_energy_efficiency_benchmark", "results")
#: (controller, label, colour, device): device "cpu" reads results/<c>_tiago7.json, another results/<c>_tiago7_<device>.json
ENERGY_CONTROLLERS = [("rak", "RAK (NEST, CPU)", "#3A3F44", "cpu"), ("rak", "RAK (SpiNNaker2)", "#D95F02", "spinnaker2"),
                      ("dls_ik", "DLS IK", "#7A7A7A", "cpu"), ("ccd_ik", "CCD IK", "#A6761D", "cpu"),
                      ("mpc_nn_dynamics", "NN dynamics + MPC", "#1B9E77", "cpu"), ("pets", "PETS", "#7570B3", "cpu")]
TICK_S = 0.05
ENERGY_DATA: List[tuple] = []   # the drawn curves of c-e, for fig6cde_energy.csv
WINDOW = 10           # ticks averaged (0.5 s of reach time): a fast tick is shorter than the counter's ~1 ms update


def energy_curve(controller: str, n: int, quantity: str, device: str = "cpu"):
    """Over reach time, the median over the run's reaches of: ``power_w`` (CPU package power above idle while the
    controller computes), ``energy_j`` (energy above idle per tick) or ``latency_s`` (compute time per tick); power and
    energy averaged over WINDOW ticks. Drawn while at least half of the reaches are still going. None if not run, or
    if the run was not measured on the resources machine.env sets up (its file's ``resources``). The curve is also
    kept in ENERGY_DATA, with the resources it was measured on, for the panel data."""

    path = os.path.join(ENERGY, "%s_tiago%d%s.json" % (controller, n, "" if device == "cpu" else "_" + device))
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    rows = document.get("rows", [])
    resources = document.get("resources") or {}
    if not rows:
        return None
    if not resources.get("as_set_up"):
        print("Fig. 6c-e: %s left out, not measured as machine.env sets up (%s)"
              % (os.path.basename(path), "; ".join(resources.get("differences", ["no resources recorded"]))))
        return None
    kernel = np.ones(WINDOW)
    traces = []
    for row in rows:
        latency, energy = np.array(row["latency_s"]), np.array(row["energy_j"])
        above = energy - float(row["idle_w"]) * latency
        summed_l = np.convolve(latency, kernel, "same")
        summed_e = np.convolve(above, kernel, "same")
        count = np.convolve(np.ones_like(latency), kernel, "same")
        tick = float(document.get("tick_s", TICK_S))
        # j_per_s, ms_per_s: per second of reach time (rak_energy_efficiency_benchmark/metrics.py), J/s above baseline
        traces.append({"power_w": summed_e / np.maximum(summed_l, 1e-12), "energy_j": summed_e / count,
                       "j_per_s": summed_e / count / tick, "latency_s": latency, "ms_per_s": 1e3 * latency / tick}[quantity])
    length = max(len(t) for t in traces)
    table = np.full((len(traces), length), np.nan)
    for i, t in enumerate(traces):
        table[i, :len(t)] = t
    keep = np.sum(np.isfinite(table), axis=0) >= max(1, (len(traces) + 1) // 2)
    median = np.nanmedian(table[:, keep], axis=0)
    if quantity in ("energy_j", "j_per_s"):
        median = np.maximum(median, 1e-9)                  # log axis: an average at or below idle is drawn at 1 nJ
    times = np.arange(int(np.sum(keep))) * float(document.get("tick_s", TICK_S))
    ENERGY_DATA.extend((controller, device, n, quantity, resources["label"], "%.2f" % t, "%.6g" % v) for t, v in zip(times, median))
    return times, median


def power_trace(controller: str, n: int, device: str = "cpu"):
    """Idle -> reach -> idle, the median over the run's reaches: the device's power with its baseline (J/s), over
    -IDLE..0 s (idle just before the reach), 0..25 s (the reach, in reach time, never ended early) and 25..25+IDLE s
    (idle just after). During the reach, J/s per second of reach time, *paced* (rak_energy_efficiency_benchmark/
    metrics.py): a tick computed in under 50 ms is filled up with baseline power, as on a device that waits for real
    time; one slower than real time spends more than a second of computing per second of reach. Reach part averaged
    over WINDOW ticks. Also returns the run's J/s above baseline (metrics.run). None if not run, or without the idle
    records."""

    path = os.path.join(ENERGY, "%s_tiago%d%s.json" % (controller, n, "" if device == "cpu" else "_" + device))
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    rows = [r for r in document.get("rows", []) if "idle_before_w" in r]
    resources = document.get("resources") or {}
    if not rows or not resources.get("as_set_up"):
        return None
    tick = float(document.get("tick_s", TICK_S))
    kernel = np.ones(WINDOW) / WINDOW
    traces = []
    for row in rows:
        latency, energy, idle = np.array(row["latency_s"]), np.array(row["energy_j"]), float(row["idle_w"])
        paced = (energy + idle * np.maximum(0.0, tick - latency)) / tick
        reach = np.convolve(np.pad(paced, WINDOW // 2, mode="edge"), kernel, "same")[WINDOW // 2:WINDOW // 2 + len(paced)]
        traces.append((np.array(row["idle_before_w"]), reach, np.array(row["idle_after_w"])))
    parts = []
    for k in range(3):
        length = min(len(t[k]) for t in traces)
        parts.append(np.median(np.array([t[k][:length] for t in traces]), axis=0))
    before, reach, after = parts
    times = np.concatenate([(np.arange(len(before)) - len(before)) * tick, np.arange(len(reach)) * tick,
                            len(reach) * tick + np.arange(len(after)) * tick])
    values = np.concatenate([before, reach, after])
    from rak_energy_efficiency_benchmark import metrics
    above = metrics.run(document)["j_per_s_above_paced"]
    ENERGY_DATA.extend((controller, device, n, "j_per_s_total_paced", resources["label"], "%.2f" % t, "%.6g" % v)
                       for t, v in zip(times, values))
    return times, values, above, len(reach) * tick


def panel(ax, letter, title, x=-.15, y=1.11, pad=6):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
    ax.set_title(title, loc="left", pad=pad)


def placeholder(ax, text):
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#C8CDD0")
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color="#8A9296")


def main() -> None:
    os.makedirs(FIGURES, exist_ok=True)
    fig = plt.figure(figsize=(WIDTH, 150 / 25.4))
    rows_gs = fig.add_gridspec(3, 1, left=.08, right=.98, bottom=.07, top=.94, hspace=.55, height_ratios=[1, 1.15, 1])

    # a - the set-ups
    top = rows_gs[0].subgridspec(1, len(ROBOTS), wspace=.08)
    for j, (key, label, _, _, colour) in enumerate(ROBOTS):
        ax = fig.add_subplot(top[0, j])
        picture = os.path.join(SETUPS, key + ".png")
        if os.path.exists(picture):
            ax.imshow(plt.imread(picture))
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        else:
            placeholder(ax, "robot set-up\n(picture to come)")
        ax.set_xlabel(label, fontsize=6, color=colour, linespacing=1.1)
        if j == 0:
            panel(ax, "a", "Robot set-ups", x=-.12, y=1.04)

    # b - the reaches; c - energy
    middle = rows_gs[1].subgridspec(1, 2, wspace=.3, width_ratios=[2, 1])
    pair = middle[0, 0].subgridspec(1, 2, wspace=.32)
    pos_ax, deg_ax = fig.add_subplot(pair[0, 0]), fig.add_subplot(pair[0, 1])
    out = []
    for j, (key, label, chain_name, pattern, colour) in enumerate(ROBOTS):
        rows = run_rows(pattern)
        radius = reach_radius_mm(chain_name, pattern)
        if rows is None or radius is None:
            for ax in (pos_ax, deg_ax):
                ax.text(j, .5, "not run yet", ha="center", va="center", rotation=90, fontsize=5.2, color="#59646A",
                        transform=ax.get_xaxis_transform())
            continue
        pose = True
        for ax, v in ((pos_ax, 100.0 * np.array([r["final_error_reach"] for r in rows])),
                      (deg_ax, np.array([r["final_error_deg"] for r in rows]) if pose else None)):
            if v is None:
                ax.text(j, .25, "position only", ha="center", va="center", rotation=90, fontsize=5.2, color="#59646A",
                        transform=ax.get_xaxis_transform())
                continue
            jitter = np.random.default_rng(j).uniform(-.22, .22, len(v))
            ax.scatter(j + jitter, v, s=5, color=colour, alpha=.5, linewidths=0, zorder=2, clip_on=False)
            q25, q50, q75 = np.percentile(v, [25, 50, 75])
            ax.errorbar(j, q50, yerr=[[q50 - q25], [q75 - q50]], fmt="o", color="#222222", elinewidth=.9, capsize=3,
                        capthick=.9, markersize=3.6, markerfacecolor="white", markeredgewidth=1.0, zorder=4)
        pos_ax.text(j, 1.02, "%d" % sum(bool(r["reached"]) for r in rows), ha="center", va="bottom", fontsize=5.8,
                    color=colour, fontweight="bold", transform=pos_ax.get_xaxis_transform())
        out += [[key, r["index"], r["final_error_reach"] * radius, 100.0 * r["final_error_reach"],
                 r["final_error_deg"] if pose else "", int(bool(r["reached"]))] for r in rows]
    for ax, limit, top_, ylabel in ((pos_ax, 100.0 * TOL_FRAC, 10.0, "Final position error (% of arm's reach)"),
                                    (deg_ax, 5.0, 12.0, "Final orientation error (deg)")):
        ax.axhline(limit, color="#59646A", lw=.8, ls=":", zorder=1)
        ax.set(ylim=(0, top_), xlim=(-.6, len(ROBOTS) - .4), xticks=range(len(ROBOTS)), ylabel=ylabel)
        ax.set_xticklabels([label.split("\n")[0].replace(" (left arm)", "\n(left arm)").replace("Franka Research 3", "FR3")
                            for _, label, _, _, _ in ROBOTS], fontsize=5.6)
        for t, robot in zip(ax.get_xticklabels(), ROBOTS):
            t.set_color(robot[4])
        ax.tick_params(axis="x", length=0)
    panel(pos_ax, "b", "RAK model on each robot, 30 targets (numbers: reached)", x=-.3, y=1.14, pad=13)
    # c - the RAK model, TIAGo 1-7 DoF: idle -> reach -> idle; legend: J/s above baseline and its multiple of 1 DoF's
    ax = fig.add_subplot(middle[0, 1])
    drawn, chips, base, end = False, False, None, None
    for n in range(1, 8):
        for device in ("cpu", "spinnaker2"):
            trace = power_trace("rak", n, device)
            if trace is None:
                continue
            times, values, above, end = trace
            if device == "cpu" and n == 1:
                base = above
            label = None
            if device == "cpu":
                label = "%d: %.0f" % (n, above) + ("" if base is None or n == 1 else " (%.1f×)" % (above / base))
            ax.plot(times, values, color=plt.cm.viridis((n - 1) / 6.0), lw=.9, ls="-" if device == "cpu" else "--", label=label)
            drawn, chips = True, chips or device != "cpu"
    if drawn:
        ax.axvspan(0, end, color="#59646A", alpha=.07, lw=0, zorder=0)
        ax.set(xlabel="Time from reach start (s)", ylabel="Energy per second (J/s)", ylim=(0, None))
        ax.set_xlim(left=ax.get_xlim()[0], right=ax.get_xlim()[1])
        ax.set_ylim(top=ax.get_ylim()[1] * 1.6)
        ax.legend(title="DoF: J/s above idle (× 1 DoF)" + ("; dashed: SpiNNaker2" if chips else ""), fontsize=5,
                  title_fontsize=5.5, frameon=False, ncol=2, loc="upper center", columnspacing=1.0, handlelength=1.5)
    else:
        placeholder(ax, "not run yet")
    panel(ax, "c", "RAK model, TIAGo 1-7 DoF" + ("" if chips else " (CPU)"), x=-.25)

    # d, e - every controller on TIAGo 7-DoF: energy and latency per tick over the reach
    bottom = rows_gs[2].subgridspec(1, 2, wspace=.3)
    for letter, col, quantity, ylabel, title in (("d", 0, "j_per_s", "Energy per second (J/s)", "Energy, TIAGo 7-DoF (legend: above idle)"),
                                                 ("e", 1, "ms_per_s", "Compute time (ms/s)", "Latency, TIAGo 7-DoF")):
        ax = fig.add_subplot(bottom[0, col])
        drawn = False
        end = None
        for key, label, colour, device in ENERGY_CONTROLLERS:
            if quantity == "j_per_s":
                trace = power_trace(key, 7, device)
                curve = None if trace is None else trace[:2]
                if trace is not None:
                    label, end = "%s: %.3g J/s" % (label, trace[2]), trace[3]
            else:
                curve = energy_curve(key, 7, quantity, device)
            if curve is not None:
                ax.plot(*curve, color=colour, lw=1.0, label=label, ls="--" if device != "cpu" else "-")
                drawn = True
        if drawn:
            if quantity == "ms_per_s":
                ax.axhline(1000.0, color="#59646A", lw=.8, ls=":", zorder=1)       # real time
                ax.set(yscale="log", xlabel="Reach time (s)", ylabel=ylabel, xlim=(0, None))
            else:
                ax.axvspan(0, end, color="#59646A", alpha=.07, lw=0, zorder=0)
                ax.set(yscale="log", xlabel="Time from reach start (s)", ylabel=ylabel)
            ax.legend(fontsize=5, frameon=False, loc="best")
        else:
            placeholder(ax, "not run yet")
        panel(ax, letter, title, x=-.12)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(FIGURES, "fig6_robots." + ext), dpi=300, facecolor="white",
                    metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(ext, {}))
    plt.close(fig)
    with open(os.path.join(FIGURES, "fig6b_reaches.csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["robot", "target_index", "final_position_error_mm", "final_position_error_pct_reach", "final_orientation_error_deg", "reached"])
        writer.writerows(out)
    if ENERGY_DATA:
        with open(os.path.join(FIGURES, "fig6cde_energy.csv"), "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["controller", "device", "dof", "quantity", "resources", "reach_time_s", "value"])
            writer.writerows(ENERGY_DATA)
    print("Fig. 6 written to", FIGURES)
