"""The controllers measured, each on TIAGo's kinematic arm (``LightRobot``: no simulator, so the CPU's power is the
controller's own), each as in its paper run:

* ``rak``: the RAK model ``rak_robot_config/tiago_<n>_dof`` (trained/), run by ``rak_inference.RakModel``'s lean loop
  (the joint angles and goal in, the joint targets out) with the inference settings ``settings``
  (``rak_inference/settings/``: NEST step, threads, image; default ``paper``: 0.1 ms, 8 threads);
* ``dls_ik``, ``ccd_ik``: the classic solvers (``baselines/dls_ik``, ``baselines/ccd_ik``), one thread;
* ``mpc_nn_dynamics``, ``pets``: the learned dynamics models trained for the paper (``results/<name>/training/model.pt``)
  with their MPC planners, in PyTorch on the CPU (``--device cuda``: on the GPU; the GPU's power is not measured).
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CONTROLLERS = ("rak", "dls_ik", "ccd_ik", "mpc_nn_dynamics", "pets")
LABELS = {"rak": "RAK (CPU, NEST)", "dls_ik": "DLS IK", "ccd_ik": "CCD IK", "mpc_nn_dynamics": "NN dynamics + MPC", "pets": "PETS"}
LEARNED_SEED = 1


def make_loop(controller: str, n: int, threads: int = 8, device: str = "cpu", settings: Optional[str] = None) -> Tuple[Any, Any]:
    """The closed loop of ``controller`` on ``tiago{n}`` (kinematic arm) and its description; ``settings``: the RAK
    model's inference settings (None: ``paper``)."""

    from benchmark.geometry.chains import get_chain
    from benchmark.plants.light_robot import LightRobot
    from benchmark.task import IkDesign, default_task

    chain = get_chain("tiago%d" % n)
    robot = LightRobot(chain)
    if controller == "rak":
        from rak_inference.model import RakModel
        from rak_inference.session import LeanSession
        model = RakModel("tiago_%d_dof" % n, settings or "paper", seed=1, threads=threads)
        described = {"controller": "RAK model, rak_robot_config/tiago_%d_dof, lean loop" % n,
                     "neurons": int(model.network.neuron_count()),
                     "synapses": int(model.backend.GetKernelStatus("num_connections"))}
        described.update(model.describe())
        return LeanSession(model, robot), described
    if controller in ("dls_ik", "ccd_ik"):
        import importlib
        module = importlib.import_module("baselines." + controller + ".controller")
        design = IkDesign(task=default_task(chain.n), kappa=1.0)
        return module.make_loop(chain, design, robot), {"controller": controller, "threads": 1}
    if controller in ("mpc_nn_dynamics", "pets"):
        import importlib

        import torch
        from baselines.learned_dynamics.controller import MpcLoop
        from baselines.learned_dynamics.protocol import build_planner, design_for, load_model
        from baselines.learned_dynamics.setup import setup
        config = importlib.import_module("baselines." + controller + ".config").CONFIG
        torch.set_num_threads(int(threads))
        torch_device, info = setup(LEARNED_SEED, device)
        model = load_model(config, chain, torch_device)
        design = design_for(chain)
        planner = build_planner(config, model, chain, design, torch_device, LEARNED_SEED * 1000 + 999)
        return MpcLoop(chain, design, robot, planner), {"controller": controller, "threads": int(threads), "device": info}
    raise ValueError("unknown controller %s (%s)" % (controller, ", ".join(CONTROLLERS)))
