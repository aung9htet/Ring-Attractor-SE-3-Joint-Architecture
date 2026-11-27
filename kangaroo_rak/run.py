"""Reaches on a Kangaroo arm: the RAK model or DLS IK, in MuJoCo (lock step through ROS 2) or on the kinematic plant.

The same task as every TIAGo reach of the paper: the 30 reported test pairs of the arm
(``reaching_benchmark.targets.pose_pairs(chain, 30, TEST_SEED)``), placement at each pair's start, the travelling
written goal, the 50 ms tick, the settle rule and the 25 s limit. Kangaroo's arms have four joints, so the task is the
position alone (``default_task``); a reach succeeds within 5% of the arm's reach of the goal.

The loop is this repo's, unchanged: the RAK model is ``ring_attractor_kinematics``'s ``PoseIkSession`` on
``build_pose_ik``; DLS IK is ``dls_ik.controller.make_loop``. Only the results go elsewhere: one file per run,
``kangaroo_rak/results/<controller>/<plant>_<arm>[_shard<i>of<n>].json``, written after every trial; running the same
command again goes on where it stopped.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from reaching_benchmark.benchmark import test_pairs, tick_progress
from reaching_benchmark.geometry.chains import get_chain, workspace
from reaching_benchmark.geometry.rotations import wrap
from reaching_benchmark.progress import Progress, say
from reaching_benchmark.task import IkDesign, default_task

from . import chains as _chains  # noqa: F401  (registers the arms)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CONTROLLERS = ("rak", "dls")
PLANTS = ("mujoco", "light")
ARMS = ("left", "right")
KERNEL_SEED = 1


def run_name(plant: str, arm: str, shard: Tuple[int, int] = (0, 1)) -> str:
    return "%s_%s" % (plant, arm) + ("_shard%dof%d" % shard if shard[1] > 1 else "")


def run_path(controller: str, plant: str, arm: str, shard: Tuple[int, int] = (0, 1)) -> str:
    return os.path.join(RESULTS, controller, run_name(plant, arm, shard) + ".json")


def read(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def write(path: str, document: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(document, stream, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v))
    os.replace(temporary, path)


def make_robot(plant: str, chain: Any, arm: str) -> Any:
    if plant == "light":
        from reaching_benchmark.plants.light_robot import LightRobot
        return LightRobot(chain)
    from .link import Ros2Link
    from .robot import KangarooRobot
    return KangarooRobot(chain, Ros2Link(arm))


def make_loop(controller: str, chain: Any, design: IkDesign, robot: Any, threads: int) -> Tuple[Any, Any, Dict[str, Any]]:
    """The controller's closed loop, its row maker and what it is (stored in the run file)."""

    if controller == "rak":
        import nest
        from ring_attractor_kinematics.control.session import PoseIkSession, trial_row
        from ring_attractor_kinematics.network.factory import build_pose_ik
        nest.set_verbosity("M_ERROR")
        _, network = build_pose_ik(nest, chain.name, design, threads=threads, seed=KERNEL_SEED)
        loop = PoseIkSession(network, robot=robot)
        return loop, trial_row, {"controller": "RAK model (spiking, NEST)", "kernel_seed": KERNEL_SEED, "threads": threads,
                                 "neurons": network.neuron_count()}
    from dls_ik.controller import DESCRIPTION, make_loop as dls_loop
    from reaching_benchmark.closed_loop import trial_row
    return dls_loop(chain, design, robot), trial_row, dict(DESCRIPTION, controller="DLS IK")


def reach(controller: str, arm: str, plant: str = "mujoco", pairs: int = 30, shard: Tuple[int, int] = (0, 1),
          threads: int = 8, max_minutes: Optional[float] = None) -> str:
    """Run (or resume) one run; returns its file."""

    started = time.time()
    chain = get_chain("kangaroo_%s4" % arm)
    design = IkDesign(task=default_task(chain.n), kappa=1.0)
    path = run_path(controller, plant, arm, shard)
    earlier = read(path)
    rows: List[Dict[str, Any]] = list(earlier.get("rows", []))
    done = {row["index"] for row in rows}
    mine = [pair for pair in test_pairs(chain, pairs) if pair.index % shard[1] == shard[0]]
    chosen = [pair for pair in mine if pair.index not in done]
    label = "%s %s" % (controller, run_name(plant, arm, shard))
    if not chosen:
        say("%s: all %d pairs done" % (label, len(rows)))
        return path
    if rows:
        say("%s: resuming after %d pairs" % (label, len(rows)))
    robot = make_robot(plant, chain, arm)
    try:
        loop, row_of, described = make_loop(controller, chain, design, robot, threads)
        loop.warm_up()
        progress = Progress(label, len(mine), len(rows), earlier.get("wall_s", 0.0), sum(bool(r["reached"]) for r in rows))
        simulated = float(earlier.get("simulated_s", 0.0))
        skipped: List[int] = []
        for position, pair in enumerate(chosen):
            if max_minutes is not None and (time.time() - started) / 60.0 > max_minutes:
                skipped = [p.index for p in chosen[position:]]
                break
            loop.place(pair.start)
            progress.start("%d" % pair.index)
            trial = loop.reach(pair.goal, pair.goal_position, on_tick=tick_progress(progress, loop, pair))
            simulated += float(trial.t[-1])
            row = row_of(trial, design)
            row.update(index=pair.index, start=pair.start.tolist(), goal_lpy=pair.goal.tolist(),
                       goal_position=pair.goal_position.tolist(), start_off_rad=float(np.max(np.abs(wrap(trial.q[0] - pair.start)))))
            rows.append(row)
            rows.sort(key=lambda r: r["index"])
            progress.finish(bool(row["reached"]), "%s pair %d: %.0f mm -> %.1f mm (%s) in %.1f s | %d done" % (
                label, pair.index, 1000 * row["start_error_reach"] * loop.radius, 1000 * row["final_error_reach"] * loop.radius,
                "reached" if row["reached"] else "missed", row["duration_s"], len(rows)))
            write(path, {"controller": controller, "arm": chain.name, "plant": plant, "design": design.describe(),
                         "reach_radius_m": float(workspace(chain).radius), "described": described, "shard": list(shard),
                         "planned": len(mine), "simulated_s": simulated, "wall_s": earlier.get("wall_s", 0.0) + time.time() - started,
                         "robot": loop.robot.describe(), "rows": rows,
                         "skipped": skipped + [p.index for p in chosen[position + 1:]]})
        progress.close()
    finally:
        if hasattr(robot, "link"):
            robot.link.close()                   # MuJoCo is left running, as found
    return path


def collect(controller: str, plant: str, arm: str) -> Optional[List[Dict[str, Any]]]:
    """Every trial of one run, its shards put together; None unless all 30 pairs are there."""

    folder = os.path.join(RESULTS, controller)
    stem = "%s_%s" % (plant, arm)
    rows: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".json") and (name == stem + ".json" or name.startswith(stem + "_shard")):
            rows += read(os.path.join(folder, name)).get("rows", [])
    rows.sort(key=lambda r: r["index"])
    return rows if [r["index"] for r in rows] == list(range(30)) else None
