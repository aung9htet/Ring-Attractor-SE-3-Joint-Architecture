"""The controllers measured, each on TIAGo's kinematic arm (``LightRobot``: no simulator, so the CPU's power is the
controller's own), each built as in its paper run:

* ``rak``: the RAK model from ``rak_tiago_inference/configs/tiago{n}/`` (config.json + weights.npz) only, through
  ``ExportedNetwork`` and ``ExportedLoop``: no calibration and nothing of ``ring_attractor_kinematics`` at run time.
  NEST on the CPU, 8 threads as the paper's runs (machine.env: THREADS);
* ``rak_improved``, ``rak_fast``: the speed test (``rak_tiago_inference/network_improved.py``): the same export, with
  the overhead around NEST removed (the same spikes), and with a 1 ms step, more threads and the fast NEST image too
  (other spikes, so its reaches are scored as well);
* ``dls_ik``, ``ccd_ik``: the classic solvers (``dls_ik.controller``, ``ccd_ik.controller``), one thread;
* ``mpc_nn_dynamics``, ``pets``: the learned dynamics models trained for the paper (``results/<name>/training/model.pt``)
  with their MPC planners, in PyTorch on the CPU (``--device cuda``: on the GPU; the GPU's power is not measured).
"""

from __future__ import annotations

import os
from typing import Any, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CONTROLLERS = ("rak", "dls_ik", "ccd_ik", "mpc_nn_dynamics", "pets", "rak_improved", "rak_fast")
LABELS = {"rak": "RAK (CPU, NEST)", "rak_improved": "RAK improved (CPU)", "rak_fast": "RAK fast (CPU)", "dls_ik": "DLS IK", "ccd_ik": "CCD IK", "mpc_nn_dynamics": "NN dynamics + MPC", "pets": "PETS"}
LEARNED_SEED = 1


def make_loop(controller: str, n: int, threads: int = 8, device: str = "cpu") -> Tuple[Any, Any]:
    """The closed loop of ``controller`` on ``tiago{n}`` (kinematic arm) and its description."""

    from reaching_benchmark.geometry.chains import get_chain
    from reaching_benchmark.plants.light_robot import LightRobot
    from reaching_benchmark.task import IkDesign, default_task

    chain = get_chain("tiago%d" % n)
    robot = LightRobot(chain)
    if controller == "rak":
        from rak_tiago_inference.loop import ExportedLoop
        from rak_tiago_inference.network import ExportedNetwork
        folder = os.path.join(REPO, "rak_tiago_inference", "configs", chain.name)
        network = ExportedNetwork(folder, threads)
        return ExportedLoop(network, robot), {"controller": "RAK model, exported network", "config": os.path.relpath(folder, REPO),
                                              "threads": threads, "neurons": network.config["neurons"],
                                              "synapses": network.config["synapses"]}
    if controller in ("rak_improved", "rak_fast"):
        from rak_tiago_inference.loop import ExportedLoop
        from rak_tiago_inference.network_improved import FastNetwork, ImprovedNetwork
        folder = os.path.join(REPO, "rak_tiago_inference", "configs", chain.name)
        network = (ImprovedNetwork if controller == "rak_improved" else FastNetwork)(folder, threads)
        described = {"controller": "RAK model, exported network, %s inference" % network.level,
                     "config": os.path.relpath(folder, REPO), "neurons": network.config["neurons"],
                     "synapses": network.config["synapses"]}
        described.update(network.describe())
        return ExportedLoop(network, robot), described
    if controller in ("dls_ik", "ccd_ik"):
        import importlib
        module = importlib.import_module(controller + ".controller")
        design = IkDesign(task=default_task(chain.n), kappa=1.0)
        return module.make_loop(chain, design, robot), {"controller": controller, "threads": 1}
    if controller in ("mpc_nn_dynamics", "pets"):
        import importlib

        import torch
        from learned_dynamics.controller import MpcLoop
        from learned_dynamics.protocol import build_planner, design_for, load_model
        from learned_dynamics.setup import setup
        config = importlib.import_module(controller + ".config").CONFIG
        torch.set_num_threads(int(threads))
        torch_device, info = setup(LEARNED_SEED, device)
        model = load_model(config, chain, torch_device)
        design = design_for(chain)
        planner = build_planner(config, model, chain, design, torch_device, LEARNED_SEED * 1000 + 999)
        return MpcLoop(chain, design, robot, planner), {"controller": controller, "threads": int(threads), "device": info}
    raise ValueError("unknown controller %s (%s)" % (controller, ", ".join(CONTROLLERS)))
