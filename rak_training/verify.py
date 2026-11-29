"""Is a trained configuration exactly its build? ``python -m rak_training verify NAME``.

Two processes, each with its own NEST kernel: one builds the network (``Trainer``, written to ``trained/`` again) and
runs it; the other loads ``trained/`` (``rak_inference.load``) and runs it. Both read every connection (source,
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


def outputs(network: Any) -> List[List[float]]:
    from benchmark.geometry import kinematics
    from benchmark.geometry.rotations import lift_pitch_yaw
    from benchmark.runner import test_pairs
    chain = network.chain
    pair = test_pairs(chain, 1)[0]
    held = (np.array(lift_pitch_yaw(chain.rotation(pair.start))), kinematics.position(chain, pair.start))
    out = []
    for t in range(TICKS):
        q = np.asarray(pair.start, dtype=float) + 0.2 * np.sin(2 * np.pi * t * 0.05 / 0.6)
        if hasattr(network, "step_ik"):
            goal = (pair.goal, pair.goal_position) if t >= 20 else held
            tick = network.step_ik(q, goal[0], goal[1])
            parts = (tick.turn, tick.offset, tick.shares, tick.joint_goal, tick.goal_held, tick.forward.held, tick.forward.tool)
        else:
            tick = network.step(q)
            parts = (tick.held, tick.tool, tick.links)
        out.append(np.concatenate([np.ravel(v) for v in parts]).tolist())
    return out


def one(mode: str, name: str) -> Dict[str, Any]:
    import nest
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
    return {"connections": total, "digest": digest, "outputs": outputs(network)}


def verify(name: str) -> bool:
    results = {}
    for mode in ("build", "load"):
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
    return same_connections and same_outputs
