"""Editable, monochrome-readable hand-path panel for ``fig1_model_alt``.

Reads the same stored Gazebo target pair (index 0) as the original Figure 1a.
The six controllers share axis limits, camera, endpoint symbols, and scale.
Path-length annotations are omitted to leave more room for the trajectories.
No neural or robot simulation is run.

Run ``python3 -m analysis.architecture.figure1_alt_paths`` from the repo root.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from benchmark.geometry.chains import get_chain
from benchmark.geometry.kinematics import position


REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "analysis" / "figures"
RESULTS = REPO / "results"
CONTROLLERS = (
    ("rak", "RAK", "ring_attractor_kinematics", "tiago7_seed1"),
    ("rak_pe", "RAK, predictive encoding", "ring_attractor_kinematics", "tiago7_seed1_predictive_encoding"),
    ("dls_ik", "DLS IK", "dls_ik", "tiago7"),
    ("ccd_ik", "CCD IK", "ccd_ik", "tiago7"),
    ("mpc_nn_dynamics", "NN dynamics + MPC", "mpc_nn_dynamics", "tiago7_seed1"),
    ("pets", "PETS", "pets", "tiago7_seed1"),
)
STYLES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (7, 2)))
MARKERS = (None, "^", "D", "v", "x", "+")
COLOURS = ("#222222", "#34699A", "#707070", "#90691E", "#177C6C", "#745A96")


def paths() -> Tuple[Dict[str, Tuple[dict, np.ndarray]], np.ndarray]:
    """Return recorded world-coordinate hand paths (mm), plus their common goal."""

    chain = get_chain("tiago7")
    found = {}
    goal = None
    for key, _, folder, stem in CONTROLLERS:
        selected = []
        for source in sorted((RESULTS / folder / "reach_gazebo").glob(stem + "*.json")):
            suffix = source.stem[len(stem):]
            if suffix and re.fullmatch(r"_shard\d+of\d+", suffix) is None:
                continue
            with source.open(encoding="utf-8") as stream:
                document = json.load(stream)
            selected.extend(row for row in document["rows"] if row["index"] == 0)
        if len(selected) != 1:
            raise ValueError("expected one Gazebo target-0 trial for %s; found %d" % (key, len(selected)))
        row = selected[0]
        xyz = 1000 * np.asarray([position(chain, np.asarray(q, dtype=float)) for q in row["q"]])
        this_goal = 1000 * np.asarray(row["goal_position"], dtype=float)
        if goal is None:
            goal = this_goal
        elif not np.allclose(this_goal, goal, atol=.01):
            raise ValueError("target-0 goals differ between controllers")
        found[key] = (row, xyz)
    return found, goal


def make(output=None, width_mm: float = 52.9, height_mm: float = 130,
         rows: int = 6, cols: int = 1, legend: bool = True) -> Path:
    """Write SVG, PDF and PNG of panel a; return its SVG path.

    ``output`` is a filename stem or any filename extension to replace. The SVG
    has live text and vector paths. The caller supplies the panel letter/title.
    The default left column uses the original Figure 1a's six-row layout;
    removing the path-ratio labels and zooming the plots preserves the visible
    chart size within a shorter column. Other six-cell layouts are supported.
    ``legend=False`` lets a composer provide the common endpoint key elsewhere.
    """

    if rows < 1 or cols < 1 or rows * cols != len(CONTROLLERS):
        raise ValueError("rows and cols must provide exactly six controller panels")
    column = cols == 1
    title_pt = 6.3 if column else 7.0
    body_pt = 5.3 if column else 5.5
    output = Path(output) if output is not None else FIGURES / "fig1a_hand_paths_alt"
    output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectories, goal = paths()
    all_points = np.vstack([xyz for _, xyz in trajectories.values()] + [goal[None]])
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    padding = .07 * np.maximum(high - low, 1)
    limits = list(zip(low - padding, high + padding))
    style = {
        "font.family": "Liberation Sans", "font.size": 7,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.hashsalt": "rak-fig1-model-alt-paths",
        "axes.linewidth": .6, "text.color": "#111111",
    }
    # From Matplotlib's own settings, not whatever an earlier figure in the same run left (python3 -m analysis all
    # draws the main figures first), so drawn alone or with the rest it is the same file.
    with matplotlib.style.context(style, after_reset=True):
        fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")
        # The titles/legend sit outside the 3-D boxes; no metric annotations
        # compete with the traces. Common axes are labelled once at lower right.
        grid = fig.add_gridspec(rows, cols, left=.012, right=.988,
                               bottom=.075 if column else .15,
                               top=(.95 if legend else .966) if column else .93,
                               hspace=.30, wspace=.04)
        for i, (key, title, _, _) in enumerate(CONTROLLERS):
            _, xyz = trajectories[key]
            ax = fig.add_subplot(grid[i // cols, i % cols], projection="3d")
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1, 1, 1, 1))
                axis.pane.set_edgecolor("#9A9A9A")
                axis._axinfo["grid"].update(color="#D5D5D5", linewidth=.4)
                axis.line.set_color("#444444")
                axis.set_major_locator(MaxNLocator(3))
            ax.plot(*xyz.T, color=COLOURS[i], lw=1.15, linestyle=STYLES[i],
                    marker=MARKERS[i], markevery=max(1, len(xyz) // 7),
                    markersize=2.2, markerfacecolor="white", markeredgewidth=.55,
                    solid_capstyle="round", clip_on=False)
            ax.scatter(*xyz[0], s=15, facecolors="white", edgecolors="black",
                       linewidths=.8, depthshade=False, zorder=5, clip_on=False)
            ax.scatter(*xyz[-1], marker="s", s=11, color="black",
                       depthshade=False, zorder=6, clip_on=False)
            ax.scatter(*goal, marker="*", s=53, facecolors="white", edgecolors="black",
                       linewidths=.8, depthshade=False, zorder=7, clip_on=False)
            ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
            ax.view_init(elev=23, azim=-55)
            ax.set_box_aspect((1.45, 1.2, 1.05), zoom=1.50 if column else 1.32)
            ax.tick_params(pad=-3.5, labelsize=body_pt, colors="#444444", length=1.5)
            if i == len(CONTROLLERS) - 1:
                ax.set_xlabel("x", fontsize=body_pt, labelpad=-10)
                ax.set_ylabel("y", fontsize=body_pt, labelpad=-10)
                ax.set_zlabel("z", fontsize=body_pt, labelpad=-10)
            else:
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.set_zticklabels([])
            # Uniform black labels also identify every trace in grayscale.
            ax.text2D(.5, 1.05, title, transform=ax.transAxes, ha="center",
                      va="bottom", fontsize=title_pt, weight="bold", color="#111111")
        if legend:
            fig.legend(handles=[
                Line2D([], [], marker="o", ls="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=3.3, label="Start"),
                Line2D([], [], marker="s", ls="none", color="black", markersize=2.8, label="End"),
                Line2D([], [], marker="*", ls="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=5.8, label="Goal"),
            ], loc="upper center" if column else "lower center",
               bbox_to_anchor=(.5, 1.003) if column else (.30, .008), ncol=3, frameon=False,
               fontsize=body_pt if column else 6.3, handletextpad=.3,
               columnspacing=.9 if column else 1.4)
        if column:
            fig.text(.5, .006, "Axes in mm", ha="center", fontsize=body_pt, color="#444444")
        else:
            fig.text(.57, .03, "Common axes in mm", ha="center", fontsize=6.2, color="#444444")
        for suffix in ("svg", "pdf", "png"):
            no_date = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}.get(suffix, {})   # a redraw is the same file
            fig.savefig(output.with_suffix("." + suffix), dpi=300, facecolor="white",
                        metadata={"Creator": "RAK Figure 1 alternate: recorded Gazebo target 0", **no_date})
        plt.close(fig)
    return output.with_suffix(".svg")


if __name__ == "__main__":
    print(make())
