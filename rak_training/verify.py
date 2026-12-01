"""Is a trained configuration exactly its build? ``python -m rak_training verify NAME``.

Two processes, each with its own NEST kernel: one builds the network (``Trainer``, written to ``trained/`` again) and
runs it; the other loads ``trained/`` (``rak_inference.load``) and runs it. For a default pose IK network a third
process runs the lean loop (``RakModel.tick``), whose joint targets must equal the full step's. Both read every connection (source,
target, delay, receptor, weight; a digest of them all) and give the network the same 60 ticks: test pair 0's start
as the goal for 20 ticks, then its goal, while every joint swings 0.2 rad, so every input changes every tick. Every
connection and every output of every tick must be the same.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np

from .train import REPO

TICKS = 60


def connections(nest: Any) -> Tuple[int, str]:
    h, total = hashlib.sha256(), 0
    ids = nest.GetNodes().tolist()
    for first in range(0, len(ids), 500):
        c = nest.GetConnections(source=nest.NodeCollection(ids[first:first + 500]))
        if len(c) == 0:
            continue
        got = c.get(["source", "target", "delay", "receptor", "weight"])
        cols = [np.asarray(got[k], dtype=np.float64) for k in ("source", "target", "delay", "receptor", "weight")]
        order = np.lexsort(cols[::-1])
        h.update(np.stack([x[order] for x in cols]).tobytes())
        total += len(order)
    return total, h.hexdigest()


def inputs(chain: Any) -> List[Any]:
    from benchmark.geometry import kinematics
    from benchmark.geometry.rotations import lift_pitch_yaw
    from benchmark.runner import test_pairs
    pair = test_pairs(chain, 1)[0]
    held = (np.array(lift_pitch_yaw(chain.rotation(pair.start))), kinematics.position(chain, pair.start))
    return [(np.asarray(pair.start, dtype=float) + 0.2 * np.sin(2 * np.pi * t * 0.05 / 0.6),) + ((pair.goal, pair.goal_position) if t >= 20 else held)
            for t in range(TICKS)]


def outputs(network: Any) -> List[List[float]]:
    out = []
    for q, goal_lpy, goal_position in inputs(network.chain):
        if hasattr(network, "step_ik"):
            tick = network.step_ik(q, goal_lpy, goal_position)
            parts = (tick.turn, tick.offset, tick.shares, tick.joint_goal, tick.goal_held, tick.forward.held, tick.forward.tool)
        else:
            tick = network.step(q)
            parts = (tick.held, tick.tool, tick.links)
        out.append(np.concatenate([np.ravel(v) for v in parts]).tolist())
    return out


def one(mode: str, name: str) -> Dict[str, Any]:
    import nest
    if mode == "lean":
        from rak_inference.model import RakModel
        model = RakModel(name)
        return {"joint_goal": [model.tick(*tick).tolist() for tick in inputs(model.network.chain)]}
    if mode == "build":
        import rak_robot_config
        from .train import Trainer
        trainer = Trainer(rak_robot_config.load(name))
        trainer.train()
        network = trainer.network
    else:
        from rak_inference.load import load
        network = load(name)
    total, digest = connections(nest)
    out = {"connections": total, "digest": digest, "outputs": outputs(network)}
    if hasattr(network, "step_ik"):
        n = network.chain.n
        out["joint_goal"] = [row[-(n + 3 + n + 9):-(3 + n + 9)] for row in out["outputs"]]  # outputs(): ..., joint_goal, goal_held, held, tool
    return out


def verify(name: str) -> bool:
    results = {}
    import rak_robot_config
    config = rak_robot_config.load(name)
    modes = ["build", "load"] + (["lean"] if config.network == "pose_ik" and config.method == "matrix" else [])
    for mode in modes:
        with tempfile.NamedTemporaryFile("r", suffix=".json") as stream:
            subprocess.run([sys.executable, "-B", "-m", "rak_training", "verify-one", mode, name, stream.name], cwd=REPO, check=True)
            results[mode] = json.load(open(stream.name, encoding="utf-8"))
    built, loaded = results["build"], results["load"]
    a, b = np.array(built["outputs"], dtype=float), np.array(loaded["outputs"], dtype=float)
    same_connections = built["connections"] == loaded["connections"] and built["digest"] == loaded["digest"]
    same_outputs = a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    print("%s: %d connections, %s; %d ticks x %d outputs, %s" % (
        name, built["connections"], "every connection the same" if same_connections else "CONNECTIONS DIFFER",
        a.shape[0], a.shape[1], "every output the same" if same_outputs else "OUTPUTS DIFFER"), flush=True)
    same_lean = True
    if "lean" in results:
        x, y = np.array(results["load"]["joint_goal"], dtype=float), np.array(results["lean"]["joint_goal"], dtype=float)
        same_lean = x.shape == y.shape and bool(np.all((x == y) | (np.isnan(x) & np.isnan(y))))
        print("%s: the lean loop's joint targets %s" % (name, "are the full step's, every tick" if same_lean else "DIFFER from the full step's"), flush=True)
    return same_connections and same_outputs and same_lean
