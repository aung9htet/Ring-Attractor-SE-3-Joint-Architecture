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
  SpiNNaker2 when run), each as two graphs. Left, energy: J/s with the baseline included over idle (2 s) -> reach
  (25 s of reach time, between dashed lines, never ended early) -> idle (2 s), median over the reaches
  (``power_trace``); the legend gives J/s above idle per second of reach time (in c with its multiple of 1 DoF's).
  Right, latency: compute time per second of reach time over the reach (ms/s; dotted: 1000 ms/s, real time), the
  legend each run's ms/s (in c with its multiple of 1 DoF's). CPU solid, SpiNNaker2 dashed.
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
ENERGY_CONTROLLERS = [("rak", "RAK (CPU)", "#6a4ce2", "cpu"), ("rak", "RAK (SpiNNaker2)", "#f47230", "spinnaker2"),
                      ("dls_ik", "DLS IK", "#00b894", "cpu"), ("ccd_ik", "CCD IK", "#f2a600", "cpu"),
                      ("mpc_nn_dynamics", "NN dynamics + MPC", "#ee7fac", "cpu"), ("pets", "PETS", "#008a17", "cpu")]
#: Fig. 6c, TIAGo 1..7 DoF: a distinct hue each, in a fixed colour-blind-checked order (7 DoF = RAK's colour in d, e)
DOF_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
#: the speed test (rak_energy_efficiency_benchmark/run_improved.bash), drawn only by ``figure --preview-improved``:
#: (controller, label, colour in d, line style in c)
SPEED_TEST = [("rak_improved", "RAK improved (CPU)", "#ec4647", (0, (3, 1.5))),
              ("rak_fast", "RAK fast (CPU)", "#3A3F44", (0, (1, 1.2)))]
PREVIEW = os.path.join(HERE, "figures", "preview")


def reached_text(controller: str, n: int) -> str:
    """``, 28/30 reached`` from a run's file, for a run whose spikes differ from the paper's (rak_fast)."""

    path = os.path.join(ENERGY, "%s_tiago%d.json" % (controller, n))
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as stream:
        rows = json.load(stream).get("rows", [])
    return ", %d/%d reached" % (sum(bool(r["reached"]) for r in rows), len(rows)) if rows else ""


def phases(ax, end: float) -> None:
    """Dashed lines where the reach starts and ends, and what each part is: idle, reach, idle."""

    for x in (0.0, end):
        ax.axvline(x, color="#59646A", lw=.7, ls="--", zorder=1)
    lo, hi = ax.get_xlim()
    for x, text in (((lo + 0.0) / 2, "idle"), (end / 2, "reach"), ((end + hi) / 2, "idle")):
        ax.text(x, .985, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.2, color="#59646A")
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
        print("Fig. 6c, d: %s left out, not measured as machine.env sets up (%s)"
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


def run_metric(controller: str, n: int, device: str, key: str):
    """metrics.run of a run's file (``key``, e.g. ms_per_s), or None if not run or not measured as set up."""

    from rak_energy_efficiency_benchmark import metrics
    path = os.path.join(ENERGY, "%s_tiago%d%s.json" % (controller, n, "" if device == "cpu" else "_" + device))
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    if not document.get("rows") or not (document.get("resources") or {}).get("as_set_up") or metrics.problems(document):
        return None
    return metrics.run(document)[key]


def latency(ax, series, title: str, relative: bool = False, ncol: int = 3, headroom: float = 15.0) -> None:
    """Compute time per second of reach time (ms/s) over the reach, one curve per (controller, DoF, label, colour,
    device); the legend gives each run's ms/s (and with ``relative``, its multiple of the first one's)."""

    drawn, base = False, None
    for key, n, label, colour, device, *style in series:
        curve = energy_curve(key, n, "ms_per_s", device)
        value = run_metric(key, n, device, "ms_per_s")
        if curve is None or value is None:
            continue
        base = value if base is None else base
        text = None
        if device == "cpu":
            text = "%s: %.0f" % (label, value) + (" (%.1f×)" % (value / base) if relative and value != base else "")
        ax.plot(*curve, color=colour, lw=1.0, label=text, ls=style[0] if style else ((0, (3, 1.5)) if device != "cpu" else "-"))
        drawn = True
    if not drawn:
        placeholder(ax, "not run yet")
        return
    ax.axhline(1000.0, color="#59646A", lw=.8, ls=":", zorder=1, label="real time")
    ax.set(yscale="log", xlabel="Reach time (s)", ylabel="Compute time (ms/s)", xlim=(0, None))
    ax.set_ylim(top=ax.get_ylim()[1] * headroom)
    ax.legend(title=title, fontsize=5, title_fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.0),
              ncol=ncol, columnspacing=1.0, handlelength=1.5)


def panel(ax, letter, title, x=-.15, y=1.11, pad=6):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
    ax.set_title(title, loc="left", pad=pad)


def placeholder(ax, text):
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#C8CDD0")
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color="#8A9296")


def main(preview: bool = False) -> None:
    """Fig. 6 -> figures/fig6_robots.*; ``preview``: with the speed test's runs added -> figures/preview/fig6_rak_speed.*
    (the paper's figure and its panel data are not written)."""

    os.makedirs(FIGURES, exist_ok=True)
    controllers = list(ENERGY_CONTROLLERS)
    if preview:
        controllers[1:1] = [(key, label, colour, "cpu") for key, label, colour, _ in SPEED_TEST]
    fig = plt.figure(figsize=(WIDTH, 205 / 25.4))
    rows_gs = fig.add_gridspec(4, 1, left=.08, right=.98, bottom=.05, top=.95, hspace=.55, height_ratios=[1, 1.05, 1, 1])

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

    # b - the reaches
    middle = rows_gs[1].subgridspec(1, 2, wspace=.22)
    pos_ax, deg_ax = fig.add_subplot(middle[0, 0]), fig.add_subplot(middle[0, 1])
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
    for ax, limit, top_, ylabel in ((pos_ax, 100.0 * TOL_FRAC, 10.0, "Final position error (% of reach)"),
                                    (deg_ax, 5.0, 12.0, "Final orientation error (deg)")):
        ax.axhline(limit, color="#59646A", lw=.8, ls=":", zorder=1)
        ax.set(ylim=(0, top_), xlim=(-.6, len(ROBOTS) - .4), xticks=range(len(ROBOTS)), ylabel=ylabel)
        ax.set_xticklabels([label.split("\n")[0].replace(" (left arm)", "\n(left arm)").replace("Franka Research 3", "FR3")
                            for _, label, _, _, _ in ROBOTS], fontsize=5.6)
        for t, robot in zip(ax.get_xticklabels(), ROBOTS):
            t.set_color(robot[4])
        ax.tick_params(axis="x", length=0)
    panel(pos_ax, "b", "RAK model on each robot, 30 targets (numbers: reached)", x=-.12, y=1.2, pad=13)

    # c - the RAK model, TIAGo 1-7 DoF: energy (idle -> reach -> idle) and latency (over the reach)
    row_c = rows_gs[2].subgridspec(1, 2, wspace=.22)
    ax = fig.add_subplot(row_c[0, 0])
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
            ax.plot(times, values, color=DOF_COLOURS[n - 1], lw=.9, ls="-" if device == "cpu" else (0, (3, 1.5)), label=label)
            drawn, chips = True, chips or device != "cpu"
    for key, label, _, style in SPEED_TEST if preview else []:
        trace = power_trace(key, 7, "cpu")
        if trace is not None:
            ax.plot(trace[0], trace[1], color=DOF_COLOURS[6], lw=.9, ls=style,
                    label="7 %s: %.0f" % (label.split()[1], trace[2]) + reached_text(key, 7))
    if drawn:
        ax.set(xlabel="Time from reach start (s)", ylabel="Energy per second (J/s)", ylim=(0, None))
        ax.set_xlim(left=ax.get_xlim()[0], right=ax.get_xlim()[1])
        ax.set_ylim(top=ax.get_ylim()[1] * (2.6 if preview else 2.1))
        phases(ax, end)
        ax.legend(title="DoF: J/s above idle (× 1 DoF)" + ("; dashed: SpiNNaker2" if chips else ""), fontsize=5,
                  title_fontsize=5.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .93),
                  columnspacing=1.0, handlelength=1.5)
    else:
        placeholder(ax, "not run yet")
    panel(ax, "c", "RAK model, TIAGo 1-7 DoF" + ("" if chips else " (CPU)") + ": energy", x=-.12)
    ax = fig.add_subplot(row_c[0, 1])
    latency(ax, [("rak", n, "%d" % n, DOF_COLOURS[n - 1], device) for n in range(1, 8) for device in ("cpu", "spinnaker2")]
            + [(key, 7, "7 " + label.split()[1], DOF_COLOURS[6], "cpu", style) for key, label, _, style in (SPEED_TEST if preview else [])],
            "DoF: ms/s (× 1 DoF)", relative=True, ncol=3 if preview else 4, headroom=9.0 if preview else 4.0)
    ax.set_title("Latency", loc="left", pad=6)

    # d - every controller on TIAGo 7-DoF: energy and latency
    row_d = rows_gs[3].subgridspec(1, 2, wspace=.22)
    ax = fig.add_subplot(row_d[0, 0])
    drawn, end = False, None
    for key, label, colour, device in controllers:
        trace = power_trace(key, 7, device)
        if trace is not None:
            end = trace[3]
            ax.plot(*trace[:2], color=colour, lw=1.0, label="%s: %.3g" % (label, trace[2]) + (reached_text(key, 7) if key == "rak_fast" else ""),
                    ls=(0, (3, 1.5)) if device != "cpu" else "-")
            drawn = True
    if drawn:
        ax.set(yscale="log", xlabel="Time from reach start (s)", ylabel="Energy per second (J/s)")
        ax.set_ylim(top=ax.get_ylim()[1] * 40)
        phases(ax, end)
        ax.legend(title="J/s above idle", fontsize=5, title_fontsize=5.5, frameon=False, loc="upper center",
                  bbox_to_anchor=(.5, .93), ncol=2, columnspacing=1.0, handlelength=1.5)
    else:
        placeholder(ax, "not run yet")
    panel(ax, "d", "Every controller, TIAGo 7-DoF: energy", x=-.12)
    ax = fig.add_subplot(row_d[0, 1])
    latency(ax, [(key, 7, label, colour, device) for key, label, colour, device in controllers], "ms/s")
    ax.set_title("Latency", loc="left", pad=6)

    if preview:
        os.makedirs(PREVIEW, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(PREVIEW, "fig6_rak_speed." + ext), dpi=300, facecolor="white",
                        metadata={"pdf": {"CreationDate": None}}.get(ext, {}))
        plt.close(fig)
        speed_table(os.path.join(PREVIEW, "fig6_rak_speed.csv"))
        print("Fig. 6 preview with the speed test written to", PREVIEW)
        return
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


def speed_table(path: str) -> None:
    """The speed test beside rak on every DoF it was run on: ms/s, J/s above idle and total, reached, median final
    position error (% of reach) -> ``path`` (CSV)."""

    from rak_energy_efficiency_benchmark import metrics
    lines = [["controller", "dof", "reaches", "ms_per_s", "j_per_s_above", "j_per_s_total", "reached",
              "median_final_position_error_pct_reach", "resources"]]
    for n in range(1, 8):
        for key in ["rak"] + [k for k, _, _, _ in SPEED_TEST]:
            file = os.path.join(ENERGY, "%s_tiago%d.json" % (key, n))
            if not os.path.exists(file):
                continue
            with open(file, encoding="utf-8") as stream:
                document = json.load(stream)
            if metrics.problems(document):
                continue
            m, rows = metrics.run(document), document["rows"]
            lines.append([key, n, m["reaches"], "%.1f" % m["ms_per_s"], "%.2f" % m["j_per_s_above"], "%.2f" % m["j_per_s_total"],
                          sum(bool(r["reached"]) for r in rows), "%.3f" % float(np.median([100 * r["final_error_reach"] for r in rows])),
                          document["resources"]["label"]])
    with open(path, "w", newline="") as stream:
        csv.writer(stream).writerows(lines)
