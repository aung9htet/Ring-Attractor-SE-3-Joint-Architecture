"""The exported RAK network, run from its two files alone (``config.json``, ``weights.npz``): no calibration, and no
code of this repository's model. This is the reference a SpiNNaker2 port replaces: the same three calls on another
back end.

* :meth:`ExportedNetwork.encode` (host, before a tick): joint angles -> Poisson rates of the joint rings' generators;
  the goal orientation (lift, pitch, yaw) -> rates of the goal rings' generators; the goal position -> bias currents of
  the goal-source neurons;
* :meth:`ExportedNetwork.step` (chip): 50 ms of the fixed spiking network;
* :meth:`ExportedNetwork.decode` (host, after a tick): the written goal rings' spikes -> the joints' next targets.

Here the back end is NEST: every node is created in id order with its exported parameters, every synapse is connected
as exported (same kernel seed and threads, so the Poisson trains are the same).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# ---- the ring codes (the formulas config.json describes; written out here so nothing else is needed) ----------
def position(m: Dict[str, Any], angle: float) -> float:
    """Fractional ring index of an angle."""

    size = float(m["size"])
    if m["circular"]:
        return float(np.mod(angle, 2.0 * np.pi) / (2.0 * np.pi) * size)
    span = float(round(m["arc_fraction"] * size))
    phase = min(max((angle - m["lower"]) / (m["upper"] - m["lower"]), 0.0), 1.0)
    return float((size - span) / 2.0 + phase * span)


def angle(m: Dict[str, Any], index: float) -> float:
    size = float(m["size"])
    if m["circular"]:
        return float(np.angle(np.exp(2j * np.pi * index / size)))
    span = float(round(m["arc_fraction"] * size))
    return float(m["lower"] + (index - (size - span) / 2.0) * ((m["upper"] - m["lower"]) / span))


def centre(m: Dict[str, Any], counts: np.ndarray) -> float:
    """Fractional ring index of the activity's centre (population vector); NaN for a silent ring."""

    total, size = float(counts.sum()), int(m["size"])
    if total <= 0.0:
        return float("nan")
    vector = np.sum(counts * np.exp(2j * np.pi * np.arange(size) / size)) / total
    index = float((np.angle(vector) % (2.0 * np.pi)) * size / (2.0 * np.pi))
    if m["circular"]:
        return index
    middle = size / 2.0
    return middle + ((index - middle + size / 2.0) % size - size / 2.0)


def bump_rates(size: int, p: float, half_width: int, rate_hz: float) -> np.ndarray:
    def window(c: int) -> np.ndarray:
        rates = np.zeros(size)
        rates[(c + np.arange(-half_width, half_width + 1)) % size] = rate_hz
        return rates
    low = int(np.floor(p))
    f = p - low
    return (1.0 - f) * window(low) + f * window(low + 1)


class ExportedNetwork:
    """``folder``: ``configs/tiago{n}``. ``threads``: as exported (8) for the same Poisson trains."""

    #: NEST's time step (ms); None: the export's (0.1). A subclass may set another (network_improved.FastNetwork)
    resolution_ms: Optional[float] = None

    def __init__(self, folder: str, threads: Optional[int] = None) -> None:
        import nest

        self.nest = nest
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as stream:
            self.config = c = json.load(stream)
        w = np.load(os.path.join(folder, "weights.npz"))
        nest.set_verbosity("M_ERROR")
        nest.ResetKernel()
        nest.SetKernelStatus({"local_num_threads": int(threads or c["nest"]["threads"]), "rng_seed": int(c["nest"]["kernel_seed"]),
                              "resolution": float(self.resolution_ms or c["timing"]["resolution_ms"])})
        names = sorted(c["models"])
        model = w["node_model"]
        # nodes, in id order, in runs of one model
        made, start = [], 0
        for i in range(1, model.size + 1):
            if i == model.size or model[i] != model[start]:
                made.append((names[model[start]], start, i))
                start = i
        seen = {name: 0 for name in names}
        for name, first, last in made:
            nodes = nest.Create(name, last - first)
            if nodes[0].global_id != first + 1:
                raise RuntimeError("node ids do not follow the export")
            k, params = seen[name], {}
            for key in c["models"][name]["parameters"]:       # all at once: NEST checks them together (V_reset < V_th)
                values = w["param/%s/%s" % (name, key)][k:k + (last - first)]
                params[key] = [list(v) for v in values] if values.ndim > 1 else values.tolist()
            if params:
                nodes.set(params)
            seen[name] += last - first
        # synapses
        indptr, target, weight = w["indptr"], w["target"], w["weight"]
        delay = w["delay"] if "delay" in w else None
        receptor = w["receptor"] if "receptor" in w else None
        source = np.repeat(np.arange(1, indptr.size, dtype=np.int64), np.diff(indptr))
        step = 2_000_000
        for a in range(0, target.size, step):
            syn: Dict[str, Any] = {"synapse_model": "static_synapse", "weight": weight[a:a + step].astype(np.float64),
                                   "delay": (delay[a:a + step].astype(np.float64) if delay is not None
                                             else np.full(min(step, target.size - a), c["timing"]["delays_ms"][0]))}
            if receptor is not None:
                syn["receptor_type"] = receptor[a:a + step].astype(np.int64)
            nest.Connect(source[a:a + step], target[a:a + step].astype(np.int64), "one_to_one", syn)
        self.recorders = nest.GetNodes({"model": "spike_recorder"})
        self.inputs, self.outputs = c["inputs"], c["outputs"]
        self.goal_gain = [w["goal_source_%d/gain_x" % i] for i in range(len(self.inputs.get("goal_sources", [])))]
        self.goal_bias = [w["goal_source_%d/bias" % i] for i in range(len(self.inputs.get("goal_sources", [])))]
        self._goal_written = np.zeros(3)
        self._history: List[np.ndarray] = []
        collection = lambda ids: nest.NodeCollection(sorted(int(i) for i in ids))  # noqa: E731
        self._joint_generators = [collection(r["generators"]) for r in self.inputs["joint_rings"]]
        self._goal_generators = [collection(r["generators"]) for r in self.inputs.get("goal_rings", [])]
        self._goal_neurons = [collection(r["neurons"]) for r in self.inputs.get("goal_sources", [])]
        self._output_recorders = [collection([r["recorder"]]) for r in self.outputs["written_goal_rings"]]
        self.t_ms = 0.0

    # ---- host, before a tick ---------------------------------------------------------------------------------
    def encode(self, q: Sequence[float], goal_lpy: Sequence[float], goal_position: Sequence[float]) -> None:
        nest, s = self.nest, self.inputs["stimulus"]

        def drive(ring: Dict[str, Any], generators: Any, a: float) -> None:
            rates = bump_rates(ring["map"]["size"], position(ring["map"], float(a)), s["half_width"], s["rate_hz"])
            nest.SetStatus(generators, [{"rate": float(r)} for r in rates])

        for ring, generators, a in zip(self.inputs["joint_rings"], self._joint_generators, q):
            drive(ring, generators, a)
        if "goal_rings" in self.inputs:
            lift, pitch, yaw = [float(v) for v in goal_lpy]
            for ring, generators, a in zip(self.inputs["goal_rings"], self._goal_generators, (yaw, pitch, lift)):
                drive(ring, generators, a)
        if "goal_sources" in self.inputs:
            space = self.inputs["workspace"]
            x = np.clip((np.asarray(goal_position, dtype=float) - space["centre_m"]) / space["radius_m"], -1.0, 1.0)
            for i, source in enumerate(self.inputs["goal_sources"]):
                if x[i] != self._goal_written[i]:
                    current = self.goal_gain[i] * x[i] + self.goal_bias[i]
                    nest.SetStatus(self._goal_neurons[i], [{"I_e": float(v)} for v in current])
            self._goal_written = x

    # ---- the network -------------------------------------------------------------------------------------------
    def step(self) -> None:
        self.nest.Simulate(float(self.config["timing"]["tick_ms"]))
        self.t_ms += float(self.config["timing"]["tick_ms"])

    # ---- host, after a tick ----------------------------------------------------------------------------------
    def counts(self) -> np.ndarray:
        """This tick's spike counts of every written goal ring (joints x ring size); clears every recorder."""

        out = []
        for ring, recorder in zip(self.outputs["written_goal_rings"], self._output_recorders):
            events = self.nest.GetStatus(recorder, "events")[0]
            first = ring["neurons"][0]
            out.append(np.bincount(np.asarray(events["senders"], dtype=int) - first, minlength=ring["map"]["size"])[: ring["map"]["size"]])
        self.nest.SetStatus(self.recorders, {"n_events": 0})       # the other recorders are not read: keep them empty
        return np.array(out, dtype=float)

    def decode(self, counts: np.ndarray) -> np.ndarray:
        """Next target of every joint (NaN where its written goal ring was silent)."""

        self._history = (self._history + [counts])[-int(self.outputs["goal_window_ticks"]):]
        window = np.sum(self._history, axis=0)
        return np.array([angle(ring["map"], centre(ring["map"], window[k])) if np.isfinite(centre(ring["map"], window[k])) else np.nan
                         for k, ring in enumerate(self.outputs["written_goal_rings"])])

    def tick(self, q: Sequence[float], goal_lpy: Sequence[float], goal_position: Sequence[float]) -> np.ndarray:
        self.encode(q, goal_lpy, goal_position)
        self.step()
        return self.decode(self.counts())
