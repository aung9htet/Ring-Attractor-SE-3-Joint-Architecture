"""The exported network as the controller of this repo's shared closed loop (``reaching_benchmark.closed_loop``): every
tick the loop moves the plant toward :meth:`ExportedLoop.targets` (the decoded written goals) and then
:meth:`ExportedLoop.advance` runs one tick of the network on the plant's new joint angles and the travelling goal.
The plant is the kinematic arm or TIAGo in Gazebo (``tiago{n}``: TIAGo's first n arm joints; the others hold)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from reaching_benchmark.closed_loop import ClosedLoop
from reaching_benchmark.geometry.chains import get_chain
from reaching_benchmark.task import IkDesign

from .network import ExportedNetwork


class ExportedLoop(ClosedLoop):
    def __init__(self, network: ExportedNetwork, robot: Any) -> None:
        c = network.config
        fields = {f.name for f in dataclasses.fields(IkDesign)}
        design = IkDesign(**{k: v for k, v in c["ik_design"].items() if k in fields})
        super().__init__(get_chain(c["arm"]["chain"]), design, robot, float(c["timing"]["tick_ms"]) / 1000.0, int(c["ring_size"]))
        self.network = network
        self.joint_goal = None

    def targets(self) -> np.ndarray:
        if self.joint_goal is None:
            return self.q.copy()
        return np.where(np.isfinite(self.joint_goal), self.joint_goal, self.q)

    def advance(self, ahead: bool = True) -> Any:
        self.joint_goal = self.network.tick(self.q, self.written_lpy, self.written_position)
        return self.joint_goal


def make_robot(plant: str, chain_name: str) -> Any:
    chain = get_chain(chain_name)
    if plant == "light":
        from reaching_benchmark.plants.light_robot import LightRobot
        return LightRobot(chain)
    from reaching_benchmark.plants.gazebo_robot import GazeboRobot, RosLink
    return GazeboRobot(chain, RosLink(camera_topic=None))
