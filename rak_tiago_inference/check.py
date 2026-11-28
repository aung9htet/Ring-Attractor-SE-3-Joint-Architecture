"""``python -m rak_tiago_inference check --dof N``: is the export complete? The original network (built by this repo)
and the network rebuilt from ``configs/tiago{N}/`` alone get the same inputs, and their outputs are compared tick by
tick: 20 ticks holding the arm at test pair 0's start with that pose as the goal, then 20 ticks with the pair's goal.

Weights are exported as float32 (NEST holds float64), so single spikes may come a step apart and the spiking
network's own variability can then grow; the check reports how far the spikes and the decoded joint targets differ and
passes when the targets agree within ``TOLERANCE_INDEX`` ring indices on every tick after the first ``goal_window``.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

from .export import CONFIGS, KERNEL_SEED, THREADS

HOLD_TICKS, REACH_TICKS = 20, 20
TOLERANCE_INDEX = 1.0


def inputs(n: int):
    from reaching_benchmark.benchmark import test_pairs
    from reaching_benchmark.geometry import kinematics
    from reaching_benchmark.geometry.chains import get_chain
    from reaching_benchmark.geometry.rotations import lift_pitch_yaw

    chain = get_chain("tiago%d" % n)
    pair = test_pairs(chain, 1)[0]
    start_lpy = np.array(lift_pitch_yaw(chain.rotation(pair.start)))
    start_position = kinematics.position(chain, pair.start)
    return ([(pair.start, start_lpy, start_position)] * HOLD_TICKS + [(pair.start, np.asarray(pair.goal), pair.goal_position)] * REACH_TICKS)


def original(n: int) -> Dict[str, np.ndarray]:
    import nest

    from ring_attractor_kinematics.network.factory import build_pose_ik
    nest.set_verbosity("M_ERROR")
    _, net = build_pose_ik(nest, "tiago%d" % n, threads=THREADS, seed=KERNEL_SEED)
    targets, counts = [], []
    for q, lpy, p in inputs(n):
        tick = net.step_ik(q, lpy, p)
        targets.append(tick.joint_goal)
        counts.append([goal.ring.counts for goal in net.goal_writing])
    return {"targets": np.array(targets), "counts": np.array(counts)}


def exported(n: int) -> Dict[str, np.ndarray]:
    from .network import ExportedNetwork
    net = ExportedNetwork(os.path.join(CONFIGS, "tiago%d" % n))
    targets, counts = [], []
    for q, lpy, p in inputs(n):
        net.encode(q, lpy, p)
        net.step()
        c = net.counts()
        counts.append(c)
        targets.append(net.decode(c))
    return {"targets": np.array(targets), "counts": np.array(counts), "network": net}


def check(n: int) -> bool:
    a = original(n)
    b = exported(n)
    net = b.pop("network")
    rings = net.outputs["written_goal_rings"]
    per_index = np.array([(r["map"]["upper"] - r["map"]["lower"]) / round(r["map"]["arc_fraction"] * r["map"]["size"])
                          if not r["map"]["circular"] else 2 * np.pi / r["map"]["size"] for r in rings])
    window = int(net.outputs["goal_window_ticks"])
    both = np.isfinite(a["targets"]) & np.isfinite(b["targets"])
    difference = np.where(both, np.abs(np.angle(np.exp(1j * (a["targets"] - b["targets"])))) / per_index, 0.0)
    same_silence = np.array_equal(np.isfinite(a["targets"][window:]), np.isfinite(b["targets"][window:]))
    identical = np.array_equal(a["counts"], b["counts"])
    largest = float(difference[window:].max()) if difference[window:].size else 0.0
    spikes_a, spikes_b = a["counts"].sum(), b["counts"].sum()
    ok = same_silence and largest <= TOLERANCE_INDEX
    print("tiago%d: written-goal spikes %s (original %d, exported %d); largest target difference %.3f ring indices "
          "(%.4f rad) after tick %d; %s" % (n, "identical" if identical else "differ", spikes_a, spikes_b, largest,
                                           float((difference * per_index)[window:].max()) if difference[window:].size else 0.0,
                                           window, "PASS" if ok else "FAIL"), flush=True)
    return ok
