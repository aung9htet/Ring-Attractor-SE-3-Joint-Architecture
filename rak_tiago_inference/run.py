"""Reaches with TIAGo's first n arm joints and the exported RAK network (``network.ExportedNetwork``: the two files of
``configs/tiago{n}/`` alone), in Gazebo (lock step) or on the kinematic plant.

The same task as every TIAGo reach of the paper: the 30 reported test pairs of the arm
(``reaching_benchmark.targets.pose_pairs(chain, 30, TEST_SEED)``), placement at each pair's start, the travelling
written goal, the 50 ms tick, the settle rule and the 25 s limit. With six joints or more the task is the full pose,
below it the position (as exported): a reach succeeds within 5 deg and 5% of the arm's reach of the goal.

The network is the plain RAK model as exported (kernel seed 1, 8 NEST threads), run by the shared closed loop with its
warm-up and placement. One file per run, ``rak_tiago_inference/results/tiago{n}_<plant>[_shard<i>of<n>].json``, written after every trial; running the same command again
goes on where it stopped.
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

from .export import CONFIGS

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PLANTS = ("gazebo", "light")


def run_name(n: int, plant: str, shard: Tuple[int, int] = (0, 1)) -> str:
    return "tiago%d_%s" % (n, plant) + ("_shard%dof%d" % shard if shard[1] > 1 else "")


def run_path(n: int, plant: str, shard: Tuple[int, int] = (0, 1)) -> str:
    return os.path.join(RESULTS, run_name(n, plant, shard) + ".json")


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


def reach(n: int, plant: str = "gazebo", pairs: int = 30, shard: Tuple[int, int] = (0, 1),
          threads: int = 8, max_minutes: Optional[float] = None) -> str:
    """Run (or resume) one run; returns its file."""

    started = time.time()
    chain = get_chain("tiago%d" % n)
    path = run_path(n, plant, shard)
    earlier = read(path)
    rows: List[Dict[str, Any]] = list(earlier.get("rows", []))
    done = {row["index"] for row in rows}
    mine = [pair for pair in test_pairs(chain, pairs) if pair.index % shard[1] == shard[0]]
    chosen = [pair for pair in mine if pair.index not in done]
    label = "exported rak %s" % run_name(n, plant, shard)
    if not chosen:
        say("%s: all %d pairs done" % (label, len(rows)))
        return path
    if rows:
        say("%s: resuming after %d pairs" % (label, len(rows)))
    from reaching_benchmark.closed_loop import trial_row

    from .loop import ExportedLoop, make_robot
    from .network import ExportedNetwork
    robot = make_robot(plant, chain.name)
    try:
        network = ExportedNetwork(os.path.join(CONFIGS, chain.name), threads)
        loop = ExportedLoop(network, robot)
        design = loop.design
        described = {"controller": "RAK model, exported network (rak_tiago_inference)", "config": os.path.relpath(
            os.path.join(CONFIGS, chain.name), os.path.dirname(HERE)), "threads": threads, "neurons": network.config["neurons"],
            "synapses": network.config["synapses"]}
        loop.warm_up()
        progress = Progress(label, len(mine), len(rows), earlier.get("wall_s", 0.0), sum(bool(r["reached"]) for r in rows))
        simulated = float(earlier.get("simulated_s", 0.0))
        skipped: List[int] = []
        for position, pair in enumerate(chosen):
            if max_minutes is not None and (time.time() - started) / 60.0 > max_minutes:
                skipped = [p.index for p in chosen[position:]]
                break
            if hasattr(loop.robot, "link"):
                loop.robot.link.put_base_back()          # TIAGo's base is not anchored in Gazebo (as the TIAGo runs)
            loop.place(pair.start)
            progress.start("%d" % pair.index)
            trial = loop.reach(pair.goal, pair.goal_position, on_tick=tick_progress(progress, loop, pair))
            simulated += float(trial.t[-1])
            row = trial_row(trial, design)
            row.update(index=pair.index, start=pair.start.tolist(), goal_lpy=pair.goal.tolist(),
                       goal_position=pair.goal_position.tolist(), start_off_rad=float(np.max(np.abs(wrap(trial.q[0] - pair.start)))))
            rows.append(row)
            rows.sort(key=lambda r: r["index"])
            progress.finish(bool(row["reached"]), "%s pair %d: %.0f mm -> %.1f mm (%s) in %.1f s | %d done" % (
                label, pair.index, 1000 * row["start_error_reach"] * loop.radius, 1000 * row["final_error_reach"] * loop.radius,
                "reached" if row["reached"] else "missed", row["duration_s"], len(rows)))
            write(path, {"arm": chain.name, "plant": plant, "design": design.describe(),
                         "reach_radius_m": float(workspace(chain).radius), "described": described, "shard": list(shard),
                         "planned": len(mine), "simulated_s": simulated, "wall_s": earlier.get("wall_s", 0.0) + time.time() - started,
                         "robot": loop.robot.describe(), "rows": rows,
                         "skipped": skipped + [p.index for p in chosen[position + 1:]]})
        progress.close()
    finally:
        if hasattr(robot, "link"):
            robot.link._unpause()                # Gazebo is left running, as found
    return path


def collect(n: int, plant: str) -> Optional[List[Dict[str, Any]]]:
    """Every trial of one run, its shards put together; None unless all 30 pairs are there."""

    folder = RESULTS
    stem = "tiago%d_%s" % (n, plant)
    rows: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".json") and (name == stem + ".json" or name.startswith(stem + "_shard")):
            rows += read(os.path.join(folder, name)).get("rows", [])
    rows.sort(key=lambda r: r["index"])
    return rows if [r["index"] for r in rows] == list(range(30)) else None
