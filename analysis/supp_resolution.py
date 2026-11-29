"""Supplementary figure: the RAK model's accuracy, latency, energy and speed at four NEST steps, TIAGo 1-7 DoF
(``experiments/supplementary/resolution/``). ``python -m analysis figure supp_resolution``.

Six panels, the NEST step on the x axis (log), one line per DoF in Fig. 6's colours; filled points: the study (NEST 3.10
built for this CPU, the improved inference, the tuned threads); open points at 0.1 ms: the paper's runs (NEST 2023,
8 threads), the reference. a: targets reached of 30; b: median final position error (% of reach; dotted: the 5%
tolerance); c: median final orientation error (deg; dotted: 5 deg), on the DoFs asked for the full pose (6, 7; 1-5 are
asked for position only); d: compute time per second of reach (ms/s, log;
dotted: real time); e: energy above idle (J/s, log); f: speed-up over the paper's run of the same DoF (its ms/s over
this one's). The selected step (Fig. 6c, d) is shaded. Writes ``analysis/figures/supp_resolution.{pdf,svg,png}``
and ``analysis/source_data/plotexports/supp_resolution.csv`` (every number drawn).
"""

from __future__ import annotations

import csv
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .diagnostics.style import DOUBLE, MM, MUTED, panel, recessive_grid, setup  # noqa: E402
from experiments.supplementary.resolution.study import SELECTED, load, rows  # noqa: E402
from .fig6 import DOF_COLOURS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "figures")
EXPORT = os.path.join(HERE, "source_data", "plotexports")
NAME = "supp_resolution"
PANELS = [("reached", "Targets reached (of 30)", False, None),
          ("position_pct", "Final position error (% of reach)", False, 5.0),
          ("orientation_deg", "Final orientation error (deg)", False, 5.0),
          ("ms_per_s", "Compute time (ms/s)", True, 1000.0),
          ("j_per_s_above", "Energy above idle (J/s)", True, None),
          ("speed_up", "Speed-up over the paper's run", True, 1.0)]


def draw() -> None:
    setup()
    plan, table = load(), rows()
    paper = {r["dof"]: r for r in table if r["config"] == "paper"}
    for r in table:
        r["speed_up"] = paper[r["dof"]]["ms_per_s"] / r["ms_per_s"] if r["dof"] in paper else float("nan")
    chosen = None
    if os.path.exists(SELECTED):                          # written by the study's select
        import yaml
        from rak_inference.model import settings
        with open(SELECTED, encoding="utf-8") as stream:
            chosen = float(settings(yaml.safe_load(stream)["selected"])["resolution_ms"])
    steps = sorted({r["resolution_ms"] for r in table if r["config"] != "paper"})
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 110 * MM), constrained_layout=True)
    for ax, letter, (key, ylabel, log, line) in zip(axes.flat, "abcdef", PANELS):
        for n in plan["dofs"]:
            if key == "orientation_deg" and paper.get(n, {}).get("task") != "pose":
                continue
            mine = sorted((r for r in table if r["dof"] == n and r["config"] != "paper"), key=lambda r: r["resolution_ms"])
            colour = DOF_COLOURS[n - 1]
            if mine:
                ax.plot([r["resolution_ms"] for r in mine], [r[key] for r in mine], "-o", color=colour, ms=3, lw=.9,
                        label="%d DoF" % n)
            if n in paper and key != "speed_up":
                ax.plot([0.1], [paper[n][key]], "o", mfc="white", mec=colour, ms=4, mew=.9, zorder=3)
        if line is not None:
            ax.axhline(line, color=MUTED, lw=.6, ls=":")
        if chosen is not None:
            ax.axvspan(chosen / 1.15, chosen * 1.15, color=MUTED, alpha=.12, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(steps or [0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(["%g" % s for s in (steps or [0.1, 0.2, 0.5, 1.0])])
        ax.minorticks_off()
        if log:
            ax.set_yscale("log")
            plain = matplotlib.ticker.FuncFormatter(lambda v, _: "%g" % v)
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: "%g" % v if ("%.0e" % v)[0] in "25" else ""))
        if key == "reached":
            ax.set_ylim(0, 31)
        ax.set(xlabel="NEST step (ms)", ylabel=ylabel)
        recessive_grid(ax)
        panel(ax, letter)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, ms=4))
    labels.append("paper's run (NEST 2023, 0.1 ms)")
    if chosen is not None:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=.12))
        labels.append("selected for Fig. 6 (%g ms)" % chosen)
    fig.legend(handles, labels, loc="outside upper center", ncol=5)
    os.makedirs(OUTPUT, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUTPUT, "%s.%s" % (NAME, ext)), dpi=300, facecolor="white",
                    metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(ext, {}))
    plt.close(fig)
    keys = ["config", "resolution_ms", "dof", "reaches", "reached", "position_pct", "orientation_deg", "ms_per_s",
            "ms_per_tick", "j_per_s_above", "j_per_s_total", "speed_up", "task", "resources"]
    with open(os.path.join(EXPORT, NAME + ".csv"), "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows([[r[k] for k in keys] for r in table])
    print("written:", OUTPUT)


if __name__ == "__main__":
    draw()
