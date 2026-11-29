"""The exported network, run faster: :class:`ImprovedNetwork`, at any NEST step (an inference configuration,
``ring_attractor_kinematics/configuration/inference/*.yaml``; :func:`make_network`).

At the export's step (0.1 ms) it gives **the same spikes** as :class:`ExportedNetwork` in the same NEST, with the
overhead around NEST removed:

- the inputs are set with one call per ring (an array of rates) instead of one Python dict per generator, and a ring
  whose rates did not change since the last tick is not sent again;
- NEST is prepared once and then run tick by tick (``Prepare`` / ``Run`` / ``Cleanup``) instead of ``Simulate`` per
  tick, which prepares and cleans up the whole kernel every 50 ms;
- the spike recorders that are never read are told to record nothing (``start`` beyond any run); they stay in the
  network, so every node keeps its id and every Poisson generator its random stream;
- the read recorders are not cleared after every tick (NEST does not allow it while a run is prepared): each tick
  reads only the spikes timed within it (the recorder's events are not in time order across threads), and every
  ``CLEAR_EVERY`` ticks the run is cleaned up, the recorders cleared, and the run prepared again at the next tick
  (``Simulate`` itself is ``Prepare`` + ``Run`` + ``Cleanup`` every tick, so where the run is cleaned up does not
  change a spike).

The resolution study's tune step checks the spikes against ``ExportedNetwork`` tick by tick. A coarser step (0.2, 0.5,
1 ms; every delay is 1 ms, every refractory time 0 or 2 ms) keeps the network but not the spikes, so those runs are
scored as well as metered. Thread waiting (``OMP_WAIT_POLICY``, ``OMP_PROC_BIND``, ``OMP_PLACES``) is set in the
environment before NEST loads; it changes no spike.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .network import ExportedNetwork, bump_rates, position

OMP_KEYS = ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")
SILENT_FROM_MS = 1.0e9          # recorders not read start recording here: never, in any run
CLEAR_EVERY = 50                # ticks between clearing the read recorders (outside a prepared run)


class ImprovedNetwork(ExportedNetwork):
    level = "improved"

    def __init__(self, folder: str, threads: Optional[int] = None, resolution_ms: Optional[float] = None) -> None:
        self.resolution_ms = resolution_ms           # None: the export's (ExportedNetwork reads it while building)
        super().__init__(folder, threads)
        nest = self.nest
        read = sorted(int(r["recorder"]) for r in self.outputs["written_goal_rings"])
        unread = [int(i) for i in self.recorders.tolist() if int(i) not in read]
        if unread:
            nest.NodeCollection(unread).set(start=SILENT_FROM_MS)
        self._read_recorders = nest.NodeCollection(read)
        self._read_until = 0.0            # ms: spikes up to here were counted in an earlier tick
        self._since_clear = 0
        self._sent: Dict[Any, np.ndarray] = {}
        self._prepared = False
        self._tick_ms = float(self.config["timing"]["tick_ms"])

    def describe(self) -> Dict[str, Any]:
        k = self.nest.GetKernelStatus()
        return {"inference": self.level, "resolution_ms": float(k["resolution"]), "threads": int(k["local_num_threads"]),
                "nest": str(getattr(self.nest, "__version__", "")),
                "omp": {key: os.environ.get(key, "") for key in OMP_KEYS}}

    # ---- host, before a tick -------------------------------------------------------------------------------------
    def _send(self, key: Any, nodes: Any, name: str, values: np.ndarray) -> None:
        last = self._sent.get(key)
        if last is not None and np.array_equal(last, values):
            return
        nodes.set({name: [float(v) for v in values]})
        self._sent[key] = values

    def encode(self, q: Sequence[float], goal_lpy: Sequence[float], goal_position: Sequence[float]) -> None:
        s = self.inputs["stimulus"]

        def rates(ring: Dict[str, Any], a: float) -> np.ndarray:
            return bump_rates(ring["map"]["size"], position(ring["map"], float(a)), s["half_width"], s["rate_hz"])

        for k, (ring, generators, a) in enumerate(zip(self.inputs["joint_rings"], self._joint_generators, q)):
            self._send(("joint", k), generators, "rate", rates(ring, a))
        if "goal_rings" in self.inputs:
            lift, pitch, yaw = [float(v) for v in goal_lpy]
            for k, (ring, generators, a) in enumerate(zip(self.inputs["goal_rings"], self._goal_generators, (yaw, pitch, lift))):
                self._send(("goal", k), generators, "rate", rates(ring, a))
        if "goal_sources" in self.inputs:
            space = self.inputs["workspace"]
            x = np.clip((np.asarray(goal_position, dtype=float) - space["centre_m"]) / space["radius_m"], -1.0, 1.0)
            for i, _ in enumerate(self.inputs["goal_sources"]):
                if x[i] != self._goal_written[i]:
                    self._goal_neurons[i].set({"I_e": [float(v) for v in self.goal_gain[i] * x[i] + self.goal_bias[i]]})
            self._goal_written = x

    # ---- the network -----------------------------------------------------------------------------------------------
    def step(self) -> None:
        if not self._prepared:
            self.nest.Prepare()
            self._prepared = True
        self.nest.Run(self._tick_ms)
        self.t_ms += self._tick_ms

    def close(self) -> None:
        if self._prepared:
            self.nest.Cleanup()
            self._prepared = False

    # ---- host, after a tick ----------------------------------------------------------------------------------------
    def counts(self) -> np.ndarray:
        out = []
        for ring, recorder in zip(self.outputs["written_goal_rings"], self._output_recorders):
            events = recorder.get("events")
            times, senders = np.asarray(events["times"], dtype=float), np.asarray(events["senders"], dtype=int)
            new = senders[(times > self._read_until) & (times <= self.t_ms + 1e-9)]
            size = ring["map"]["size"]
            out.append(np.bincount(new - ring["neurons"][0], minlength=size)[:size])
        self._read_until = self.t_ms + 1e-9
        self._since_clear += 1
        if self._since_clear >= CLEAR_EVERY:
            self.close()
            self._read_recorders.set(n_events=0)
            self._since_clear = 0
        return np.array(out, dtype=float)


def make_network(folder: str, config: Any, threads: int) -> ImprovedNetwork:
    """The network of ``folder`` run as the inference configuration ``config`` says (``InferenceConfig``)."""

    if config.inference != "improved":
        raise ValueError("unknown inference %s" % config.inference)
    return ImprovedNetwork(folder, threads, config.resolution_ms)
