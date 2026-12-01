"""A trained RAK network, run: :class:`RakModel`, the parent every use of the model goes through.

``RakModel("tiago_7_dof", settings="paper", seed=1)`` loads ``rak_robot_config/tiago_7_dof/trained/`` into this
process's NEST (``load.py``: the recorded build replayed, the state for running restored) and runs it as the inference
settings say (``settings/<name>.yaml``: NEST step, threads; the kernel seed is the run's own). Two ways to run it:

* **full** (:attr:`network`): the network object with everything it reads every tick (``step_ik``: the turn, the
  offset, the shares, every ring and sheet, the read-outs; ``step`` for a forward network). Every experiment of the
  paper runs it, through :meth:`session` (the closed-loop controller) or directly.
* **lean** (:meth:`encode`, :meth:`step`, :meth:`decode`, :meth:`tick`): only the inputs and the outputs: the joint
  angles and the goal in, the joint targets out. The same writes and the same simulation as full, so the same spikes
  and the same joint targets (``python -m rak_training verify`` checks it); it reads nothing else, and its unread spike
  recorders record nothing. The energy runs use it; it is the reference for a port to other hardware (SpiNNaker2):
  ``encode`` / ``step`` / ``decode`` are the three calls to implement there.

``silence(group)`` and ``restore(...)`` turn named neuron groups off and on (``trained/groups.json``), as the
experiments' lesions do.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "settings")
SILENT_FROM_MS = 1.0e9          # unread recorders start recording here: never


def settings(name: str) -> Dict[str, Any]:
    """``settings/<name>.yaml``: resolution_ms, threads (a number, or ``tuned``), image, description."""

    path = os.path.join(SETTINGS, name + ".yaml")
    if not os.path.exists(path):
        raise ValueError("no inference settings %s (%s)" % (name, ", ".join(sorted(f[:-5] for f in os.listdir(SETTINGS) if f.endswith(".yaml")))))
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class RakModel:
    def __init__(self, name: str, settings_name: str = "paper", seed: Optional[int] = None, threads: Optional[int] = None) -> None:
        from .load import load
        self.name = name
        self.settings = settings(settings_name)
        if threads is None and isinstance(self.settings.get("threads"), int):
            threads = int(self.settings["threads"])
        self.network = load(name, threads=threads, seed=seed, resolution_ms=float(self.settings["resolution_ms"]))
        self.backend = self.network.backend
        self._lean_ready = False

    # ---- full --------------------------------------------------------------------------------------------------
    def session(self, robot: Any = None) -> Any:
        """The network as the closed loop's controller (``session.py``: ``PoseIkSession``)."""

        from .session import PoseIkSession
        return PoseIkSession(self.network, robot=robot)

    def describe(self) -> Dict[str, Any]:
        k = self.backend.GetKernelStatus()
        return {"config": self.name, "settings": self.settings, "resolution_ms": float(k["resolution"]),
                "threads": int(k["local_num_threads"]), "seed": int(k["rng_seed"]),
                "nest": str(getattr(self.backend, "__version__", "")),
                "omp": {key: os.environ.get(key, "") for key in ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")}}

    # ---- named groups --------------------------------------------------------------------------------------------
    def silence(self, joint: int, site: str) -> Any:
        """One joint's ``motor`` or ``allocation`` neurons off (as the joint-loss experiments)."""

        return self.network.lesion_joint(joint, site)

    def restore(self, lesion: Any) -> None:
        self.network.restore(lesion)

    # ---- lean ----------------------------------------------------------------------------------------------------
    def _lean_setup(self) -> None:
        net, b = self.network, self.backend
        if getattr(net, "method", "matrix") != "matrix" or not hasattr(net, "goal_writing"):
            raise ValueError("the lean loop runs the default pose IK network (method matrix); %s is not one" % self.name)
        self._read = [goal.ring for goal in net.goal_writing]
        read_ids = {int(ring.recorder.tolist()[0]) for ring in self._read}
        recorders = [int(i) for i in b.GetNodes({"model": "spike_recorder"}).tolist()]
        unread = [i for i in recorders if i not in read_ids]
        if unread:
            b.SetStatus(b.NodeCollection(unread), {"start": SILENT_FROM_MS})
        self._read_recorders = b.NodeCollection(sorted(read_ids))
        self._sent: Dict[Any, np.ndarray] = {}
        self._history: List[np.ndarray] = []
        self._lean_ready = True

    def _send(self, key: Any, ring: Any, angle: float) -> None:
        from rak_training.model.spiking.ring_attractor import STIMULUS_HALF_WIDTH, STIMULUS_RATE_HZ, fractional_bump_rates
        rates = fractional_bump_rates(ring.size, ring.mapping.position(angle), STIMULUS_HALF_WIDTH, STIMULUS_RATE_HZ)
        last = self._sent.get(key)
        if last is not None and np.array_equal(last, rates):
            return
        ring.generators.set({"rate": [float(r) for r in rates]})
        self._sent[key] = rates

    def encode(self, q: Sequence[float], goal_lpy: Sequence[float], goal_position: Sequence[float]) -> None:
        """The joint angles on the joint rings, the goal's lift, pitch, yaw on the goal rings and its position on the
        goal sources: the same values the full step writes."""

        from rak_training.model.spiking.populations import set_value
        if not self._lean_ready:
            self._lean_setup()
        net = self.network
        for k, (ring, angle) in enumerate(zip(net.rings, np.asarray(q, dtype=float).reshape(-1))):
            self._send(("joint", k), ring, float(angle))
        if net.ik_design.orientation:
            lift, pitch, yaw = [float(v) for v in goal_lpy]
            for c, (ring, angle) in enumerate(zip(net.goal_rings, (yaw, pitch, lift))):
                self._send(("goal", c), ring, angle)
        if net.ik_design.position:
            scaled = np.clip(net.space.scaled(goal_position), -1.0, 1.0)
            for i, (source, value) in enumerate(zip(net.goal_sources, scaled)):
                if value != net._goal_written[i]:
                    set_value(self.backend, source, [float(value)])
            net._goal_written = scaled

    def step(self) -> None:
        net = self.network
        self.backend.Simulate(float(net.options.tick_ms))
        net.t_ms += float(net.options.tick_ms)

    def decode(self) -> np.ndarray:
        """Every joint's next target (rad; NaN while its written goal ring is silent), from the written goal rings'
        spikes over the last ``goal_window`` ticks, as the full step decodes them."""

        net, b = self.network, self.backend
        counts = []
        for ring in self._read:
            senders = np.asarray(ring.recorder.get("events")["senders"], dtype=int)
            counts.append(np.bincount(senders - ring.first_id, minlength=ring.size).astype(float)[: ring.size])
        self._read_recorders.set({"n_events": 0})
        self._history = (self._history + [np.array(counts)])[-int(net.ik_design.goal_window):]
        window = np.sum(self._history, axis=0)
        out = np.full(len(self._read), np.nan)
        for k, ring in enumerate(self._read):
            index = ring.mapping.population_vector_index(window[k])
            if np.isfinite(index):
                out[k] = ring.mapping.angle(index)
        return out

    def tick(self, q: Sequence[float], goal_lpy: Sequence[float], goal_position: Sequence[float]) -> np.ndarray:
        self.encode(q, goal_lpy, goal_position)
        self.step()
        return self.decode()


def load_network(chain: str, network: str = "pose_ik", method: str = "matrix", options: Optional[Dict[str, Any]] = None,
                 seed: Optional[int] = None, threads: Optional[int] = None, design: Any = None, settings_name: str = "paper") -> Any:
    """The trained network an experiment asks for (``rak_robot_config.find``: arm, network, method, build options), run
    with its kernel seed and threads; its full network object (``RakModel.network``). ``design``: the run's task design;
    it may differ from the trained one only in the loop gain ``kappa``, which the closed loop reads and no build does."""

    import dataclasses

    import rak_robot_config
    model = RakModel(rak_robot_config.find(chain, network, method, options), settings_name, seed=seed, threads=threads)
    net = model.network
    if design is not None:
        if dataclasses.replace(design, kappa=net.ik_design.kappa) != net.ik_design:
            raise ValueError("the run's design differs from the trained network's beyond kappa: train a configuration for it")
        net.ik_design = design
    return net
