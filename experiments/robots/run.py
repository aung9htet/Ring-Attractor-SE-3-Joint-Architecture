"""Reaches with the RAK model on a robot (Fig. 6b), in its simulator (lock step) or on the kinematic plant.

The same task as every TIAGo reach of the paper: the arm's 30 test pairs (``benchmark.runner.test_pairs``, or the
robot's own checked pairs: UR5e), placement at each pair's start, the travelling written goal, the 50 ms tick, the
settle rule and the 25 s limit; the network is ``rak_robot_config/<network>`` (trained/), run with the paper's inference
settings (NEST 0.1 ms, 8 threads, kernel seed 1). One file per run, ``results/robots/<robot>/<plant>[_<arm>]
[_shard<i>of<n>].json``, written after every reach; running the same command again goes on where it stopped.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def load() -> Dict[str, Any]:
    with open(os.path.join(HERE, "experiment.yaml"), encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def spec(robot: str) -> Dict[str, Any]:
    robots = load()["robots"]
    if robot not in robots:
        raise ValueError("robot: one of %s" % ", ".join(robots))
    return robots[robot]


def run_name(robot: str, arm: str, plant: str, shard: Tuple[int, int] = (0, 1)) -> str:
    many = len(spec(robot)["arms"]) > 1
    return plant + ("_" + arm if many else "") + ("_shard%dof%d" % shard if shard[1] > 1 else "")


def results_folder(robot: str) -> str:
    """``results/robots/<robot>`` (experiment.yaml); under ``RESULTS_ROOT`` instead when that is set (as benchmark.results)."""

    relative = spec(robot)["results"]
    root = os.environ.get("RESULTS_ROOT")
    if root:
        return os.path.join(root, os.path.relpath(relative, "results"))
    return os.path.join(REPO, relative)


def run_path(robot: str, arm: str, plant: str, shard: Tuple[int, int] = (0, 1)) -> str:
    return os.path.join(results_folder(robot), run_name(robot, arm, plant, shard) + ".json")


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


def make_robot(robot: str, arm: str, plant: str, chain: Any) -> Any:
    """The plant: the kinematic arm (``light``) or the robot's simulator (``robots/<robot>/robot.yaml``)."""

    import robots
    if plant == "light":
        from benchmark.plants.light_robot import LightRobot
        return LightRobot(chain)
    described = robots.robots()[robot]
    if described["simulator"] == "gazebo_ros1":
        from benchmark.plants.gazebo_arm import make
        joints = next(iter(described["arms"].values()))["joints"]
        return make(chain, [j["name"] for j in joints[:chain.n]], described["command_topic"])
    if described["simulator"] == "mujoco_ros2":
        from benchmark.plants.mujoco_kangaroo import make
        return make(chain, arm)
    raise ValueError("%s: no plant for simulator %s" % (robot, described["simulator"]))


def test_pairs(robot: str, chain: Any, count: int) -> List[Any]:
    if spec(robot).get("pairs"):
        from robots.ur5e import pairs
        return pairs.test_pairs(chain, count)
    from benchmark.runner import test_pairs as shared
    return shared(chain, count)


def reach(robot: str, arm: Optional[str] = None, plant: Optional[str] = None, pairs: Optional[int] = None,
          shard: Tuple[int, int] = (0, 1), threads: Optional[int] = None, max_minutes: Optional[float] = None) -> str:
    """Run (or resume) one run; returns its file."""

    import rak_robot_config
    from benchmark.geometry.chains import get_chain, workspace
    from benchmark.geometry.rotations import wrap
    from benchmark.progress import Progress, say
    from benchmark.runner import tick_progress
    from rak_inference.model import RakModel
    from rak_inference.session import trial_row

    plan, mine_spec = load(), spec(robot)
    arm = arm or next(iter(mine_spec["arms"]))
    plant = plant or mine_spec["plant"]
    pairs = int(pairs or plan["pairs"])
    threads = int(threads or plan["threads"])
    started = time.time()
    config = rak_robot_config.load(mine_spec["arms"][arm])
    model = None
    path = run_path(robot, arm, plant, shard)
    earlier = read(path)
    rows: List[Dict[str, Any]] = list(earlier.get("rows", []))
    done = {row["index"] for row in rows}
    import robots as _robots
    _robots.register()
    chain = get_chain(config.chain)
    mine = [pair for pair in test_pairs(robot, chain, pairs) if pair.index % shard[1] == shard[0]]
    chosen = [pair for pair in mine if pair.index not in done]
    label = "rak %s %s" % (chain.name, run_name(robot, arm, plant, shard))
    if not chosen:
        say("%s: all %d pairs done" % (label, len(rows)))
        return path
    if rows:
        say("%s: resuming after %d pairs" % (label, len(rows)))
    plant_robot = make_robot(robot, arm, plant, chain)
    try:
        model = RakModel(config.name, "paper", seed=int(plan["seed"]), threads=threads)
        loop = model.session(plant_robot)
        design = loop.design
        described = {"model": "RAK model (spiking, NEST), rak_robot_config/%s" % config.name, "neurons": model.network.neuron_count()}
        described.update(model.describe())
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
            row = trial_row(trial, design)
            row.update(index=pair.index, start=pair.start.tolist(), goal_lpy=pair.goal.tolist(),
                       goal_position=pair.goal_position.tolist(), start_off_rad=float(np.max(np.abs(wrap(trial.q[0] - pair.start)))))
            if mine_spec.get("pairs"):
                from robots.ur5e.pairs import candidate
                row["candidate"] = candidate(pair.index)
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
        if hasattr(plant_robot, "link"):
            plant_robot.link.close()                  # the simulator is left running, as found
    return path


def collect(robot: str, arm: str, plant: str) -> Optional[List[Dict[str, Any]]]:
    """Every reach of one run, its shards put together; None unless all its pairs are there."""

    folder, stem = results_folder(robot), run_name(robot, arm, plant)
    rows: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".json") and (name == stem + ".json" or name.startswith(stem + "_shard")):
            rows += read(os.path.join(folder, name)).get("rows", [])
    rows.sort(key=lambda r: r["index"])
    return rows if [r["index"] for r in rows] == list(range(load()["pairs"])) else None
