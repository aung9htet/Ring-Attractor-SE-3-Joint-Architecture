"""Draft Fig. 7: where in TIAGo's workspace the RAK model's final pose error is larger (not a paper figure yet).

Two versions, one drawing:

* ``python -m analysis figure fig7_initial``: the stored runs, kinematic seeds 1-3 on the 30 test targets (the median
  over the seeds per target; Gazebo seed 1 as open circles in c). Few targets: most cells of the ball are not measured;
* ``python -m analysis figure fig7``: the ``reach_workspace`` run (one target in every reachable cell; kinematic arm,
  seed 1). Before or during the run it draws what is there.

The ball: centre at arm_1's joint origin, radius L = the summed links (``benchmark.geometry.chains.workspace``), cut
into 60 directions (Fibonacci sphere) × 3 distance shells (``benchmark.targets``). The colour of a target or cell is
its final position error (mm, hand to goal); orientation error is in the table (c). A cell is the median of its
targets; no smoothing, no filling in. White: reachable, not measured; grey hatched: no joint
pose within the limits puts the hand there (400,000 drawn).

Panels: **a** the TIAGo (MuJoCo render, ``analysis/workspace/``) in the ball, each direction coloured by the median
over its targets in every shell; targets at their place (faded behind the robot); **b** each shell as an equal-area map
seen from the robot (azimuth from its front, left on the left; the height is sin(elevation)); **c** a table of the
orientation error for every combination of the goal's lift, pitch and yaw ranges (one row each), per distance shell
and in all (median and number of targets; bold: the largest of each column). Per distance shell: ``fig7[_initial]_table.csv``.

Writes ``analysis/figures/fig7_workspace[_initial].{pdf,svg,png}`` and the panel data
``analysis/source_data/plotexports/fig7[_initial]_{targets,cells,directions,table,orientation_table}.csv``.
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cm  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402

from . import common  # noqa: E402
from .diagnostics.style import setup  # noqa: E402
from benchmark.targets import WORKSPACE_ORIENTATION_EDGES  # noqa: E402

WIDTH_MM, HEIGHT_MM = 178.0, 216.0
MM = 1 / 25.4
TOL_DEG, TOL_FRAC = 5.0, 0.05
KINEMATIC = ["reach_kinematic/tiago7_seed%d.json" % s for s in (1, 2, 3)]
GAZEBO = "reach_gazebo/tiago7_seed1.json"
WORKSPACE = "reach_workspace/tiago7_seed1.json"
#: the error colours: light = small (defined once, for every panel); the same scale in both versions
ERROR_CMAP = ListedColormap(cm.Reds(np.linspace(0.06, 0.95, 256)), name="final_position_error")
ERROR_CMAP.set_over(cm.Reds(1.0))
NORM = Normalize(0.0, 50.0)                # mm
NORM_DEG = Normalize(0.0, 5.0)             # degrees
#: the hand-orientation ranges of the table (c): every combination is a row, degrees
ANGLE_BINS = dict(zip(("lift", "pitch", "yaw"), ([int(v) for v in e] for e in WORKSPACE_ORIENTATION_EDGES)))
INK, MUTED = "#1F1F1E", "#6B6A66"
OUT_OF_REACH = (0.85, 0.85, 0.85, 1.0)
OUT_OF_REACH_LINES = (0.55, 0.57, 0.59, 1.0)   # the diagonal lines over out-of-reach cells
NOT_MEASURED = (1.0, 1.0, 1.0, 1.0)
#: how see-through the ball is: its back surface, its front surface, and the front surface over the robot (fraction)
BACK_ALPHA, FRONT_ALPHA, OVER_ROBOT = 0.55, 0.42, 0.12
SHELL_NAMES = ["0.4–0.6 L", "0.6–0.8 L", "0.8–1.0 L"]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "workspace-map", "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
}


# ---- data --------------------------------------------------------------------------------------------------------------
def scaled_error(deg: float, reach: float) -> float:
    """Only to check each stored ``reached`` flag against its final errors (5° and 5% of L); not drawn."""

    return max(float(deg) / TOL_DEG, float(reach) / TOL_FRAC)


def layout_of(document: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The ball's cells: from the run file when it has them, else made again (the same seeded draw)."""

    if document is not None and "workspace" in document:
        w = document["workspace"]
        return {"centre": np.array(w["centre_m"]), "radius": float(w["radius_m"]), "directions": np.array(w["directions"]),
                "edges": tuple(w["shell_edges"]), "counts": np.array(w["draw_counts"]), "planned": len(w["cells"])}
    from benchmark.targets import workspace_layout
    w = workspace_layout("tiago7")
    return {"centre": w.centre, "radius": w.radius, "directions": w.directions, "edges": w.edges, "counts": w.counts,
            "planned": len(w.pairs)}


def targets(source: str) -> Dict[str, Any]:
    """Per target: goal position (torso_lift_link, m), the errors of every run, and the value drawn."""

    from benchmark.geometry.chains import get_chain
    from benchmark.targets import workspace_cell

    if source == "initial":
        runs = [("kinematic seed %d" % (k + 1), name, common.read(common.RAK / name)) for k, name in enumerate(KINEMATIC)]
        gazebo = common.read(common.RAK / GAZEBO)
        document = None
    else:
        path = common.RAK / WORKSPACE
        document = common.read(path) if path.exists() else None
        runs = [("kinematic seed 1", WORKSPACE, document)] if document is not None else []
        gazebo = None
    layout = layout_of(document)
    by_index: Dict[int, Dict[str, Any]] = {}
    for label, name, run in runs:
        for row in run["rows"]:
            entry = by_index.setdefault(int(row["index"]), {"goal": np.array(row["goal_position"]),
                                                            "lpy": np.degrees(np.array(row["goal_lpy"], dtype=float)), "runs": []})
            if not np.array_equal(entry["goal"], np.array(row["goal_position"])):
                raise SystemExit("%s: target %d has another goal than in the other runs" % (name, row["index"]))
            reached = scaled_error(row["final_error_deg"], row["final_error_reach"]) <= 1.0
            if reached != bool(row["reached"]):
                raise SystemExit("%s: target %d's reached flag does not match its final errors" % (name, row["index"]))
            entry["runs"].append({"source": label, "file": name, "deg": float(row["final_error_deg"]),
                                  "mm": 1000 * layout["radius"] * float(row["final_error_reach"]),
                                  "reached": bool(row["reached"])})
    gazebo_by_index = {int(r["index"]): r for r in gazebo["rows"]} if gazebo else {}
    indices = sorted(by_index)
    goals = np.array([by_index[i]["goal"] for i in indices]).reshape(-1, 3)
    shell, direction, distance = workspace_cell(get_chain("tiago7"), goals, layout["directions"], layout["edges"]) if indices else (
        np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    out = []
    for k, i in enumerate(indices):
        entry = by_index[i]
        g = gazebo_by_index.get(i)
        if g is not None and not np.array_equal(np.array(g["goal_position"]), entry["goal"]):
            raise SystemExit("Gazebo target %d has another goal" % i)
        relative = entry["goal"] - layout["centre"]
        out.append({"index": i, "goal": entry["goal"], "lpy": entry["lpy"], "runs": entry["runs"],
                    "e": float(np.median([r["mm"] for r in entry["runs"]])),
                    "deg": float(np.median([r["deg"] for r in entry["runs"]])),
                    "mm": float(np.median([r["mm"] for r in entry["runs"]])),
                    "e_range": (min(r["mm"] for r in entry["runs"]), max(r["mm"] for r in entry["runs"])),
                    "missed": [r["source"] for r in entry["runs"] if not r["reached"]],
                    "shell": int(max(shell[k], 0)), "direction": int(direction[k]), "r_over_L": float(distance[k]),
                    "azimuth": float(np.degrees(np.arctan2(relative[1], relative[0]))),
                    "elevation": float(np.degrees(np.arcsin(relative[2] / np.linalg.norm(relative)))),
                    "gazebo": None if g is None else {"e": 1000 * layout["radius"] * float(g["final_error_reach"]),
                                                      "deg": float(g["final_error_deg"]),
                                                      "mm": 1000 * layout["radius"] * float(g["final_error_reach"]),
                                                      "reached": bool(g["reached"])}})
    return {"layout": layout, "targets": out, "runs": [name for _, name, _ in runs], "source": source,
            "gazebo": GAZEBO if gazebo else None}


def cell_table(data: Dict[str, Any]) -> Dict[str, Any]:
    """Median per cell (shell, direction) and per direction (all shells), with each one's state."""

    layout, rows = data["layout"], data["targets"]
    shells, directions = layout["counts"].shape
    cell = np.full((shells, directions), np.nan)
    per_direction = np.full(directions, np.nan)
    n_cell = np.zeros((shells, directions), dtype=int)
    for s in range(shells):
        for d in range(directions):
            values = [r["e"] for r in rows if r["shell"] == s and r["direction"] == d]
            n_cell[s, d] = len(values)
            if values:
                cell[s, d] = float(np.median(values))
    n_direction = np.zeros(directions, dtype=int)
    for d in range(directions):
        values = [r["e"] for r in rows if r["direction"] == d]
        n_direction[d] = len(values)
        if values:
            per_direction[d] = float(np.median(values))
    return {"cell": cell, "n_cell": n_cell, "direction": per_direction, "n_direction": n_direction,
            "reachable_cell": layout["counts"] > 0, "reachable_direction": layout["counts"].sum(axis=0) > 0}


def colours(values: np.ndarray, reachable: np.ndarray) -> np.ndarray:
    out = np.array(ERROR_CMAP(NORM(np.nan_to_num(values, nan=0.0))))
    out[np.isnan(values) & reachable] = NOT_MEASURED
    out[~reachable] = OUT_OF_REACH
    return out


# ---- panels ------------------------------------------------------------------------------------------------------------
def panel(ax, letter: str, title: str, x: float = -0.02, y: float = 1.0) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")
    ax.set_title(title, loc="left", pad=4)


def placeholder(ax, text: str) -> None:
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#C8CDD0")
    ax.text(.5, .5, text, transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color="#8A9296")


def draw_render(ax, data: Dict[str, Any], table: Dict[str, Any]) -> None:
    from .workspace import sphere

    try:
        render = sphere.load(common.read)
    except FileNotFoundError:
        placeholder(ax, "TIAGo render to come\n(python -m analysis.workspace scene, render)")
        return
    layout = data["layout"]
    torso = np.array(render["scene"]["torso_lift_link"])
    to_world = lambda p: (torso[:3, :3] @ np.atleast_2d(p).T).T + torso[:3, 3]  # noqa: E731
    centre = to_world(layout["centre"])[0]
    directions = (torso[:3, :3] @ layout["directions"].T).T
    reachable = table["reachable_direction"]
    picture = sphere.composite(render, centre, layout["radius"], directions, colours(table["direction"], reachable),
                               ~reachable, BACK_ALPHA, FRONT_ALPHA, OVER_ROBOT, stripe=OUT_OF_REACH_LINES)
    rim = sphere.outline(render["camera"], centre, layout["radius"])
    pad = 18
    x0, x1 = int(max(rim[:, 0].min() - pad, 0)), int(min(rim[:, 0].max() + pad, picture.shape[1]))
    y0, y1 = int(max(rim[:, 1].min() - pad, 0)), int(min(rim[:, 1].max() + pad, picture.shape[0]))
    ax.imshow(picture[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="antialiased", rasterized=True)
    for line in sphere.grid_lines(centre, layout["radius"]):
        pixel, seen = sphere.visibility(line, render, centre)
        for state, colour, width in ((1, "#9AA3A8", .35), (2, "#3F4549", .45)):
            shown = np.where(seen == state, 1.0, np.nan)
            ax.plot(pixel[:, 0] * shown, pixel[:, 1] * shown, color=colour, lw=width, solid_capstyle="round")
    ax.plot(rim[:, 0], rim[:, 1], color="#3F4549", lw=.6)
    rows = data["targets"]
    if rows:
        goals = to_world(np.array([r["goal"] for r in rows]))
        pixel, seen = sphere.visibility(goals, render, centre)
        values = np.array([r["e"] for r in rows])
        order = np.argsort(seen, kind="stable")
        for k in order:
            alpha = 0.35 if seen[k] == 0 else 1.0
            ax.scatter(pixel[k, 0], pixel[k, 1], s=9, c=[values[k]], cmap=ERROR_CMAP, norm=NORM, edgecolors="white",
                       linewidths=.4, alpha=alpha, zorder=4)
    shoulder = sphere.project(centre[None], render["camera"])[0][0]
    ax.plot(*shoulder, marker="+", color=INK, ms=5, mew=.7, zorder=6)
    top = sphere.project((centre + [0, 0, layout["radius"]])[None], render["camera"])[0][0]
    ax.annotate("", xy=top, xytext=shoulder, arrowprops={"arrowstyle": "-", "color": INK, "lw": .5, "ls": (0, (2, 1.5))})
    ax.text(top[0] + 14, top[1] + 0.25 * (shoulder[1] - top[1]), "L = %.0f mm" % (1000 * layout["radius"]), fontsize=6, color=INK,
            va="center", bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": .8})
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.axis("off")


def equal_area(ax, data: Dict[str, Any], table: Dict[str, Any], shell: int, bottom: bool) -> None:
    layout = data["layout"]
    az = np.radians(np.linspace(-180, 180, 721))
    s = np.linspace(-1, 1, 361)
    A, S = np.meshgrid(az, s)
    C = np.sqrt(1 - S * S)
    unit = np.stack([C * np.cos(A), C * np.sin(A), S], axis=-1)
    cell = np.argmax(unit.reshape(-1, 3) @ layout["directions"].T, axis=1).reshape(A.shape)
    picture = colours(table["cell"][shell], table["reachable_cell"][shell])[cell]
    hatched = (~table["reachable_cell"][shell])[cell]
    from .workspace.sphere import stripes
    picture[hatched & stripes(hatched.shape, 24)] = OUT_OF_REACH_LINES
    ax.imshow(picture, extent=(180, -180, -1, 1), origin="lower", aspect="auto", interpolation="nearest", rasterized=True)
    edges = np.zeros(cell.shape, bool)
    edges[:, 1:] |= cell[:, 1:] != cell[:, :-1]
    edges[1:, :] |= cell[1:, :] != cell[:-1, :]
    ax.imshow(np.dstack([np.ones(cell.shape + (3,)), edges[..., None] * 0.9]), extent=(180, -180, -1, 1), origin="lower",
              aspect="auto", interpolation="nearest", rasterized=True)
    mine = [r for r in data["targets"] if r["shell"] == shell]
    if mine:
        ax.scatter([r["azimuth"] for r in mine], [np.sin(np.radians(r["elevation"])) for r in mine], s=7,
                   c=[r["e"] for r in mine], cmap=ERROR_CMAP, norm=NORM, edgecolors=INK, linewidths=.35, zorder=3)
    ax.set_xlim(180, -180)
    ax.set_ylim(-1, 1)
    ax.set_xticks([180, 90, 0, -90, -180])
    ax.set_xticklabels(["back", "left", "front", "right", "back"] if bottom else [])
    ax.set_yticks(np.sin(np.radians([-60, 0, 60])))
    ax.set_yticklabels(["−60°", "0°", "60°"])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.5)
        spine.set_color("#8A9296")
    ax.tick_params(length=2, pad=1.5)
    ax.text(1.02, .5, SHELL_NAMES[shell], transform=ax.transAxes, rotation=270, va="center", ha="left", fontsize=6)


def summary_rows(data: Dict[str, Any]) -> List[List[str]]:
    """Per shell and for all targets: count, position and orientation error, median (interquartile range)."""

    def spread(values: List[float], digits: int) -> str:
        if not values:
            return "–"
        q1, m, q3 = np.percentile(values, [25, 50, 75])
        return "%.*f (%.*f–%.*f)" % (digits, m, digits, q1, digits, q3)
    rows = data["targets"]
    out = []
    for k, name in enumerate(SHELL_NAMES + ["all"]):
        mine = rows if name == "all" else [r for r in rows if r["shell"] == k]
        out.append([name, str(len(mine)), spread([r["mm"] for r in mine], 1), spread([r["deg"] for r in mine], 2)])
    return out


def in_range(value: float, low: float, high: float, last: bool) -> bool:
    return low <= value < high or (last and value == high)


def orientation_rows(data: Dict[str, Any]) -> List[List[Any]]:
    """Every combination of lift, pitch and yaw ranges (one row each), and per distance shell and all shells: the
    targets in it and their orientation error (median, quartiles)."""

    import itertools
    out = []
    names = list(ANGLE_BINS)
    ranges = [list(zip(ANGLE_BINS[n][:-1], ANGLE_BINS[n][1:])) for n in names]
    for combo in itertools.product(*ranges):
        mine = [r for r in data["targets"]
                if all(in_range(r["lpy"][k], lo, hi, hi == ANGLE_BINS[names[k]][-1]) for k, (lo, hi) in enumerate(combo))]
        row: List[Any] = [v for pair in combo for v in pair]
        for shell in list(range(len(SHELL_NAMES))) + [None]:
            deg = [r["deg"] for r in mine if shell is None or r["shell"] == shell]
            q = np.percentile(deg, [25, 50, 75]) if deg else [np.nan] * 3
            row += [len(deg)] + [round(float(v), 3) for v in q]
        out.append(row)
    return out


def orientation_table(ax, data: Dict[str, Any]) -> None:
    """Panel c: one row per combination of hand-orientation ranges (lift, pitch, yaw); per distance shell and all, the
    median orientation error and n. Bold: the largest median in each column."""

    ax.axis("off")
    rows = orientation_rows(data)
    shells = SHELL_NAMES + ["all"]
    x_orient = [0.06, 0.18, 0.30]
    x_dist = [0.50, 0.64, 0.78, 0.92]
    n_lines = len(rows) + 2
    step = 1.0 / n_lines
    medians = np.array([[row[6 + 4 * s + 2] for s in range(4)] for row in rows], dtype=float)
    worst = np.nanmax(np.where(np.isnan(medians), -np.inf, medians), axis=0)
    ax.text(np.mean(x_orient), 1 - step / 2, "Hand orientation (goal)", transform=ax.transAxes, ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=INK)
    ax.text(np.mean(x_dist), 1 - step / 2, "Distance of the hand from the shoulder", transform=ax.transAxes, ha="center",
            va="center", fontsize=6.4, fontweight="bold", color=INK)
    for x0, x1 in ((0.0, 0.37), (0.43, 1.0)):
        ax.plot([x0, x1], [1 - step, 1 - step], transform=ax.transAxes, color=INK, lw=.4, clip_on=False)
    for x, name in zip(x_orient + x_dist, ["Lift", "Pitch", "Yaw"] + shells):
        ax.text(x, 1 - 1.5 * step, name, transform=ax.transAxes, ha="center", va="center", fontsize=6.2, fontweight="bold", color=INK)
    # nesting: lift is the outer block (9 rows, written once), pitch the inner group (3 rows, once), yaw every row
    per_lift, per_pitch = 9, 3
    for block in range(len(rows) // per_lift):
        top, bottom = 1 - (2 + block * per_lift) * step, 1 - (2 + (block + 1) * per_lift) * step
        if block % 2 == 0:
            ax.add_patch(plt.Rectangle((0, bottom), 1, top - bottom, transform=ax.transAxes, facecolor="#F2F4F5",
                                       edgecolor="none", zorder=0, clip_on=False))
        lo, hi = rows[block * per_lift][0:2]
        ax.text(x_orient[0], (top + bottom) / 2, "%d° to %d°" % (lo, hi), transform=ax.transAxes, ha="center", va="center",
                fontsize=6.0, fontweight="bold", color=INK)
        for group in range(per_lift // per_pitch):
            g_top = top - group * per_pitch * step
            lo, hi = rows[block * per_lift + group * per_pitch][2:4]
            ax.text(x_orient[1], g_top - per_pitch * step / 2, "%d° to %d°" % (lo, hi), transform=ax.transAxes, ha="center",
                    va="center", fontsize=5.8, color=INK)
            if group:
                ax.plot([0.12, 1], [g_top, g_top], transform=ax.transAxes, color="#C8CDD0", lw=.35, clip_on=False)
        if block:
            ax.plot([0, 1], [top, top], transform=ax.transAxes, color="#6B6A66", lw=.5, clip_on=False)
    for k, row in enumerate(rows):
        y = 1 - (k + 2.5) * step
        ax.text(x_orient[2], y, "%d° to %d°" % tuple(row[4:6]), transform=ax.transAxes, ha="center", va="center",
                fontsize=5.8, color=INK)
        for s, x in enumerate(x_dist):
            n, m = row[6 + 4 * s], row[6 + 4 * s + 2]
            text = "–" if not n else "%.2f (%d)" % (m, n)
            ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center", fontsize=5.8, color=INK,
                    fontweight="bold" if n and m == worst[s] else "normal")
    for y, width in ((1.0, .7), (1 - 2 * step, .5), (0.0, .7)):
        ax.plot([0, 1], [y, y], transform=ax.transAxes, color=INK, lw=width, clip_on=False)


# ---- figure ------------------------------------------------------------------------------------------------------------
def write_csv(name: str, header: List[str], rows: List[List[Any]]) -> None:
    os.makedirs(common.EXPORT, exist_ok=True)
    with open(os.path.join(common.EXPORT, name), "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def exports(prefix: str, data: Dict[str, Any], table: Dict[str, Any]) -> None:
    layout = data["layout"]
    directions = layout["directions"]
    az = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    el = np.degrees(np.arcsin(np.clip(directions[:, 2], -1, 1)))
    out = []
    for r in data["targets"]:
        for run in r["runs"] + ([dict(r["gazebo"], source="gazebo seed 1", file=data["gazebo"])] if r["gazebo"] else []):
            out.append([run["source"], run["file"], r["index"], *np.round(r["goal"], 6), round(r["r_over_L"], 5),
                        round(r["azimuth"], 3), round(r["elevation"], 3), r["shell"], r["direction"], round(run["mm"], 3),
                        round(run["deg"], 4), int(run["reached"])])
        out.append(["median of the kinematic runs (drawn)", "", r["index"], *np.round(r["goal"], 6), round(r["r_over_L"], 5),
                    round(r["azimuth"], 3), round(r["elevation"], 3), r["shell"], r["direction"], round(r["mm"], 3),
                    round(r["deg"], 4), ""])
    write_csv(prefix + "_targets.csv", ["source", "run_file", "target_index", "goal_x_m", "goal_y_m", "goal_z_m", "r_over_L",
                                        "azimuth_deg_from_front", "elevation_deg", "shell", "direction",
                                        "final_position_error_mm", "final_orientation_error_deg", "reached"], out)
    columns = ["lift_from_deg", "lift_to_deg", "pitch_from_deg", "pitch_to_deg", "yaw_from_deg", "yaw_to_deg"]
    for shell in ["0.4-0.6L", "0.6-0.8L", "0.8-1.0L", "all"]:
        columns += ["%s_targets" % shell] + ["%s_orientation_error_deg_%s" % (shell, q) for q in ("q25", "median", "q75")]
    write_csv(prefix + "_orientation_table.csv", columns, orientation_rows(data))
    write_csv(prefix + "_table.csv", ["distance_shell", "targets", "position_error_mm_median_iqr",
                                      "orientation_error_deg_median_iqr"], summary_rows(data))

    def state(reachable: bool, n: int) -> str:
        return "measured" if n else ("reachable, not measured" if reachable else "out of reach")
    cells = [[s, SHELL_NAMES[s], d, round(az[d], 3), round(el[d], 3), state(bool(table["reachable_cell"][s, d]), int(table["n_cell"][s, d])),
              int(table["n_cell"][s, d]), "" if np.isnan(table["cell"][s, d]) else round(float(table["cell"][s, d]), 3),
              int(layout["counts"][s, d])] for s in range(layout["counts"].shape[0]) for d in range(len(az))]
    write_csv(prefix + "_cells.csv", ["shell", "shell_range", "direction", "azimuth_deg_from_front", "elevation_deg", "state",
                                      "targets", "median_position_error_mm", "poses_drawn_in_cell"], cells)
    write_csv(prefix + "_directions.csv", ["direction", "azimuth_deg_from_front", "elevation_deg", "state", "targets",
                                           "median_position_error_mm"],
              [[d, round(az[d], 3), round(el[d], 3), state(bool(table["reachable_direction"][d]), int(table["n_direction"][d])),
                int(table["n_direction"][d]), "" if np.isnan(table["direction"][d]) else round(float(table["direction"][d]), 3)]
               for d in range(len(az))])


def draw_source(source: str) -> None:
    setup()
    plt.rcParams.update(STYLE)
    data = targets(source)
    table = cell_table(data)
    name = "fig7_workspace_initial" if source == "initial" else "fig7_workspace"
    prefix = "fig7_initial" if source == "initial" else "fig7"

    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))

    def box(x: float, y: float, w: float, h: float):
        """An axes from its top-left corner and size, in mm."""
        return fig.add_axes([x / WIDTH_MM, 1 - (y + h) / HEIGHT_MM, w / WIDTH_MM, h / HEIGHT_MM])

    n = len(data["targets"])
    ax = box(6, 7, 98, 86)
    draw_render(ax, data, table)
    panel(ax, "a", "Final error over TIAGo's reach ball", x=-0.01)

    for k in range(3):
        ax = box(118, 10 + k * 26.5, 52, 21)
        equal_area(ax, data, table, k, bottom=(k == 2))
        if k == 0:
            panel(ax, "b", "Each distance shell, seen from the shoulder", x=-0.14, y=1.07)
    cax = box(118, 92, 52, 2.4)
    bar = fig.colorbar(cm.ScalarMappable(norm=NORM, cmap=ERROR_CMAP), cax=cax, orientation="horizontal", extend="max",
                       ticks=[0, 10, 20, 30, 40, 50])
    bar.set_label("Final position error (mm)", fontsize=5.6, labelpad=2)
    bar.ax.tick_params(labelsize=5.6, length=2)
    bar.outline.set_linewidth(.4)
    key = box(118, 103, 52, 6)
    key.axis("off")
    unmeasured = bool(np.any(table["reachable_cell"] & (table["n_cell"] == 0)))
    entries = ([(NOT_MEASURED, False, "not measured")] if unmeasured else []) + [(OUT_OF_REACH, True, "out of reach")]
    for x, (fill, hatch, label) in zip((0.0, 0.45), entries):
        key.add_patch(plt.Rectangle((x, .2), .06, .6, facecolor=fill, edgecolor="#8A9296", lw=.4, hatch="/////" if hatch else None))
        key.text(x + .08, .5, label, va="center", fontsize=5.6)
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)


    ax = box(12, 117, 160, 96)
    orientation_table(ax, data)
    fig.text(6 / WIDTH_MM, 1 - 114.5 / HEIGHT_MM, "c", fontweight="bold", fontsize=9, va="bottom")
    fig.text(12 / WIDTH_MM, 1 - 114.5 / HEIGHT_MM, "Final orientation error by goal orientation", fontsize=7.5, va="bottom")

    os.makedirs(common.FIGURES, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(common.FIGURES, name + "." + ext), dpi=300, facecolor="white",
                    metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(ext, {}))
    plt.close(fig)
    exports(prefix, data, table)
    print("wrote analysis/figures/%s.{pdf,svg,png} and plotexports/%s_*.csv (%d targets, %d of %d cells measured)"
          % (name, prefix, n, int((table["n_cell"] > 0).sum()), int(table["reachable_cell"].sum())))


def draw() -> None:
    """``python -m analysis figure fig7``."""

    draw_source("workspace")
