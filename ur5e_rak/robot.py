"""The arm in Gazebo as the robot of the closed loop: this repo's Gazebo robot (``GazeboRobot``: ``follow`` sends the
targets and lets one 50 ms tick of physics pass, ``reset`` moves the arm to a start and waits until it is still),
unchanged, over :class:`~.link.ArmLink`. Its own ``__init__`` admits TIAGo chains only, so that one method is repeated."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from reaching_benchmark.geometry.chains import Chain
from reaching_benchmark.plants.gazebo_robot import GazeboRobot


class ArmRobot(GazeboRobot):
    def __init__(self, chain: Chain, link: Any) -> None:
        self.chain = chain
        self.link = link
        self.limits = chain.limits()
        self.q = np.zeros(chain.n)
        self.others = np.zeros(0)
        self.lag = np.zeros(chain.n)
        self.velocity = np.zeros(chain.n)
        self.locked: Dict[int, float] = {}
        self.read()
        self.target = self.q.copy()

    def describe(self) -> dict:
        return {"robot": "gazebo", "chain": self.chain.name, "physics_step_s": self.link.physics_step_s,
                "tolerance": self.tolerance}
