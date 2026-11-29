"""Training a configuration: its network built from the robot's arm and the calibrations, recorded, and saved to
``rak_robot_config/<name>/trained/`` (README there).

:class:`Trainer` is the parent every configuration uses: :meth:`Trainer.build` builds the network a ``RobotConfig``
asks for (the closed-loop pose IK, or the forward network alone) with the shared calibrations
(``ring_attractor_kinematics/artifacts/``, robot-independent), through a :class:`RecordingBackend`; :meth:`Trainer.save`
writes the recorded calls (``network.npz``, ``network.json``), the state for running (``state.pkl``), every named
group (``groups.json``) and a manifest. A robot that needs something else overrides one method.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from typing import Any, Dict

from .record import RecordingBackend, save_calls
from .state import save_state

#: the build's own kernel settings; the running ones (threads, seed, step) are inference settings. Nothing of the build
#: draws from NEST's random numbers (every random start potential is seeded in NumPy), so the network does not
#: depend on them.
BUILD_THREADS, BUILD_SEED = 8, 1
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


class Trainer:
    def __init__(self, config: Any) -> None:
        self.config = config

    def design(self) -> Any:
        from ring_attractor_kinematics.config import IkDesign, default_task
        from reaching_benchmark.geometry.chains import get_chain
        task = self.config.task if self.config.task != "default" else default_task(get_chain(self.config.chain).n)
        return IkDesign(task=task)

    def build(self, backend: Any) -> Any:
        from ring_attractor_kinematics.network.factory import build_forward, build_pose_ik
        options: Dict[str, Any] = dict(self.config.options)
        if self.config.network == "forward":
            return build_forward(backend, self.config.chain, threads=BUILD_THREADS, seed=BUILD_SEED, **options)[1]
        return build_pose_ik(backend, self.config.chain, self.design(), method=self.config.method, threads=BUILD_THREADS,
                             seed=BUILD_SEED, **options)[1]

    def train(self) -> str:
        import nest
        import robots
        robots.register()
        recorder = RecordingBackend(nest)
        started = time.time()
        network = self.network = self.build(recorder)
        folder = self.config.trained
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)
        save_calls(recorder.calls, folder)
        calls, recorder.calls = len(recorder.calls), []      # the arrays are on disk; let them go
        network.backend = nest
        save_state(network, folder)
        self.save_groups(network, folder)
        self.save_manifest(nest, folder, time.time() - started, calls)
        return folder

    def save_groups(self, network: Any, folder: str) -> None:
        """Every named group's node ids, for reading and silencing by name (``rak_inference``)."""

        groups: Dict[str, Any] = {}
        for name, members in network.lesion_classes().items():
            groups["class:" + name] = [{"name": g_name, "ids": [int(i) for i in nodes.tolist()]} for g_name, nodes, _ in members]
        for attribute in ("rings", "goal_rings", "motor_rings"):
            for ring in getattr(network, attribute, []) or []:
                groups["ring:" + ring.name] = {"neurons": [int(i) for i in ring.neurons.tolist()],
                                               "generators": [int(i) for i in ring.generators.tolist()]}
        for writing in getattr(network, "goal_writing", []) or []:
            groups["written_goal:" + writing.ring.name] = {"neurons": [int(i) for i in writing.ring.neurons.tolist()]}
        with open(os.path.join(folder, "groups.json"), "w", encoding="utf-8") as stream:
            json.dump({"what": "every named group of the network and its NEST node ids", "groups": groups}, stream, indent=1)

    def save_manifest(self, nest: Any, folder: str, seconds: float, calls: int) -> None:
        def digest(path: str) -> str:
            h = hashlib.sha256()
            with open(path, "rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
            return h.hexdigest()
        from ring_attractor_kinematics.calibration.artifacts import ARTIFACTS
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
        manifest = {"config": self.config.describe(), "built_s": round(seconds, 1), "calls": calls,
                    "build_kernel": {"threads": BUILD_THREADS, "seed": BUILD_SEED},
                    "nest": str(getattr(nest, "__version__", "")), "code": commit or "unknown",
                    "calibration": {f: digest(os.path.join(ARTIFACTS, f)) for f in sorted(os.listdir(ARTIFACTS))},
                    "files": {f: digest(os.path.join(folder, f)) for f in sorted(os.listdir(folder))}}
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=1)


def train(name: str) -> str:
    import rak_robot_config
    return Trainer(rak_robot_config.load(name)).train()
