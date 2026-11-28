"""Export the RAK model for TIAGo with n joints (chain ``tiago{n}``) as a fixed spiking network: two files that hold
everything needed to run it, with no calibration and no code of this repository.

The network is built once by this repository (``ring_attractor_kinematics.network.factory.build_pose_ik``, kernel seed
1, 8 threads, the plain RAK model), exactly as for the paper's TIAGo reaches. Building it is the set-up: calibration
and decoders turn into weights and bias currents. Nothing is simulated yet (time 0). From then on the network does not
change; per 50 ms tick the host only writes inputs and reads outputs (see README.md). This module reads the built
network back from NEST and writes:

``configs/tiago{n}/config.json`` (readable): the arm and task, timing, neuron models and their parameters, every group
of nodes, and the inputs and outputs with how to encode and decode them.

``configs/tiago{n}/weights.npz``: every node (model, per-node parameters), every synapse in CSR form by source
(``indptr`` over node ids, ``target``, ``weight`` in pA as float32, ``delay`` and ``receptor`` where they vary), and
the goal-position encoders.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(HERE, "configs")
KERNEL_SEED = 1
THREADS = 8
CHUNK = 2000                       # source nodes per GetConnections call
#: per-node parameters kept for each model (everything that sets the dynamics; the rest are NEST bookkeeping)
NEURON_PARAMS = ("C_m", "E_L", "I_e", "V_m", "V_min", "V_reset", "V_th", "t_ref", "tau_m")
PARAMS = {"iaf_psc_alpha": NEURON_PARAMS + ("tau_syn_ex", "tau_syn_in"),
          "iaf_psc_alpha_multisynapse": NEURON_PARAMS + ("tau_syn",),
          "poisson_generator": ("rate", "start", "stop", "origin"),
          "spike_recorder": ()}


def ring_map(mapping: Any) -> Dict[str, Any]:
    return {"size": int(mapping.size), "lower": float(mapping.lower), "upper": float(mapping.upper),
            "circular": bool(mapping.circular), "arc_fraction": float(mapping.arc_fraction)}


def ids(collection: Any) -> List[int]:
    return [int(i) for i in collection.tolist()]


def export(n: int, out: str = CONFIGS) -> str:
    import nest

    from reaching_benchmark.geometry.chains import workspace
    from ring_attractor_kinematics.network.factory import build_pose_ik
    from ring_attractor_kinematics.neurons.ring_layout import STIMULUS_HALF_WIDTH, STIMULUS_RATE_HZ, STIMULUS_WEIGHT

    started = time.time()
    nest.set_verbosity("M_ERROR")
    chain, net = build_pose_ik(nest, "tiago%d" % n, threads=THREADS, seed=KERNEL_SEED)
    design = net.ik_design
    nodes = nest.GetNodes()
    node_ids = np.array(nodes.tolist(), dtype=np.int64)
    if not np.array_equal(node_ids, np.arange(1, node_ids.size + 1)):
        raise RuntimeError("node ids are not 1..N")
    models = list(nest.GetStatus(nodes, "model"))
    model_names = sorted(set(models))
    if set(model_names) - set(PARAMS):
        raise RuntimeError("unexpected node models: %s" % (set(model_names) - set(PARAMS)))
    arrays: Dict[str, np.ndarray] = {"node_model": np.array([model_names.index(m) for m in models], dtype=np.uint8)}
    # node parameters, per model in id order
    for name in model_names:
        members = nodes[[i for i, m in enumerate(models) if m == name]]
        for key in PARAMS[name]:
            values = members.get(key)
            arrays["param/%s/%s" % (name, key)] = np.asarray(values if isinstance(values, (list, tuple)) else [values], dtype=np.float64)
    # synapses, CSR by source
    targets, weights, delays, receptors, counts = [], [], [], [], np.zeros(node_ids.size, dtype=np.int64)
    synapse_models = set()
    for first in range(0, node_ids.size, CHUNK):
        conns = nest.GetConnections(source=nodes[first:min(first + CHUNK, node_ids.size)])
        if len(conns) == 0:
            continue
        got = conns.get(["source", "target", "weight", "delay", "receptor", "synapse_model"])
        s = np.asarray(got["source"], dtype=np.int64)
        order = np.lexsort((np.asarray(got["target"]), s))
        s = s[order]
        targets.append(np.asarray(got["target"], dtype=np.uint32)[order])
        weights.append(np.asarray(got["weight"], dtype=np.float32)[order])
        delays.append(np.asarray(got["delay"], dtype=np.float32)[order])
        receptors.append(np.asarray(got["receptor"], dtype=np.uint8)[order])
        counts += np.bincount(s - 1, minlength=node_ids.size)
        synapse_models |= set(got["synapse_model"])
    if synapse_models != {"static_synapse"}:
        raise RuntimeError("unexpected synapse models: %s" % synapse_models)
    target, weight = np.concatenate(targets), np.concatenate(weights)
    delay, receptor = np.concatenate(delays), np.concatenate(receptors)
    arrays.update(indptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64), target=target, weight=weight)
    delay_values = np.unique(delay)
    if delay_values.size > 1:
        arrays["delay"] = delay
    if np.any(receptor):
        arrays["receptor"] = receptor
    # inputs and outputs
    inputs: Dict[str, Any] = {
        "stimulus": {"rate_hz": float(STIMULUS_RATE_HZ), "half_width": int(STIMULUS_HALF_WIDTH), "weight_pa": float(STIMULUS_WEIGHT),
                     "law": "rates over the ring: a window of 2 * half_width + 1 neurons at rate_hz, centred at the "
                            "fractional ring position p = position(angle); for fractional p, (1 - f) * window(floor p) + "
                            "f * window(floor p + 1), f = p - floor p (indices modulo size)"},
        "joint_rings": [{"joint": j.name, "generators": ids(ring.generators), "neurons": ids(ring.neurons), "map": ring_map(ring.mapping)}
                        for j, ring in zip(chain.joints, net.rings)],
    }
    if design.orientation:
        inputs["goal_rings"] = [{"angle": name, "generators": ids(ring.generators), "neurons": ids(ring.neurons), "map": ring_map(ring.mapping)}
                                for name, ring in zip(("yaw", "pitch", "lift"), net.goal_rings)]
    if design.position:
        space = net.space
        inputs["goal_sources"] = [{"axis": "xyz"[i], "neurons": ids(source.neurons), "encoder": "goal_source_%d/gain_x, goal_source_%d/bias" % (i, i)}
                                  for i, source in enumerate(net.goal_sources)]
        inputs["workspace"] = {"centre_m": [float(v) for v in space.centre], "radius_m": float(space.radius),
                               "law": "x = clip((goal_position - centre) / radius, -1, 1) per axis; then each neuron of the "
                                      "axis' source gets I_e = gain_x * x + bias (pA)"}
        for i, source in enumerate(net.goal_sources):
            t = source.tuning
            arrays["goal_source_%d/gain_x" % i] = (t.gain * t.encoders[:, 0] / t.radius).astype(np.float64)
            arrays["goal_source_%d/bias" % i] = np.asarray(t.bias, dtype=np.float64)
    outputs = {"goal_window_ticks": int(design.goal_window),
               "law": "per joint, sum each written-goal neuron's spikes over the last goal_window ticks; the activity "
                      "centre is the angle of the population vector sum(c_i * exp(2 pi i j / size)); on a bounded ring it "
                      "is read on the side of the seam nearer the arc; angle(index) is the joint's next target (a silent "
                      "ring: keep the joint where it is)",
               "written_goal_rings": [{"joint": j.name, "neurons": ids(goal.ring.neurons), "recorder": ids(goal.ring.recorder)[0],
                                       "map": ring_map(goal.ring.mapping)} for j, goal in zip(chain.joints, net.goal_writing)]}
    config = {
        "arm": {"chain": chain.name, "joints": [j.name for j in chain.joints], "lower": [float(j.lower) for j in chain.joints],
                "upper": [float(j.upper) for j in chain.joints], "circular": [bool(j.circular) for j in chain.joints],
                "reach_radius_m": float(workspace(chain).radius)},
        "task": design.task, "ik_design": design.describe(), "method": net.method,
        "timing": {"tick_ms": float(net.options.tick_ms), "resolution_ms": float(nest.GetKernelStatus("resolution")),
                   "delays_ms": [float(v) for v in delay_values]},
        "nest": {"version": nest.__version__, "kernel_seed": KERNEL_SEED, "threads": THREADS},
        "ring_size": int(net.calibrations.ring_size),
        "models": {name: {"count": int(models.count(name)), "parameters": list(PARAMS[name])} for name in model_names},
        "groups": groups(models),
        "neurons": int(sum(models.count(m) for m in model_names if m.startswith("iaf"))), "synapses": int(target.size),
        "inputs": inputs, "outputs": outputs,
        "files": {"weights.npz": "node_model (index into sorted model names), param/<model>/<name> (per node of that model, "
                                 "in id order), indptr/target/weight[/delay][/receptor] (CSR synapses by source id; ids "
                                 "start at 1, indptr is indexed by id - 1), goal_source_<i>/gain_x and /bias"},
    }
    folder = os.path.join(out, chain.name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=1)
    np.savez_compressed(os.path.join(folder, "weights.npz"), **arrays)
    print("%s: %d neurons, %d synapses, %.0f MB, %.0f s" % (chain.name, config["neurons"], config["synapses"],
                                                          os.path.getsize(os.path.join(folder, "weights.npz")) / 1e6, time.time() - started),
          flush=True)
    return folder


def groups(models: List[str]) -> List[Dict[str, Any]]:
    """Runs of consecutive ids with one model (a summary for reading; the NPZ has every node)."""

    out, start = [], 0
    for i in range(1, len(models) + 1):
        if i == len(models) or models[i] != models[start]:
            out.append({"model": models[start], "first_id": start + 1, "last_id": i})
            start = i
    return out
