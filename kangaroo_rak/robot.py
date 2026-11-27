"""One Kangaroo arm in MuJoCo as the robot of the closed loop, over a :class:`~kangaroo_rak.link.Ros2Link`.

The calls and their behaviour are those of this repo's Gazebo robot (``reaching_benchmark.plants.gazebo_robot.GazeboRobot``):
``follow`` sends the joint targets and lets one tick of physics pass, ``reset`` moves the arm to a start and waits
until it is there and still, ``lock`` holds a joint where it is. That module imports ROS 1 (``rospy``) on load and
this image is ROS 2, so the few methods are repeated here, line for line, rather than inherited (the file stays
untouched). As the SO-3 repo's ``KangarooRobot``, the tolerance is 0.005 rad and the description adds the link's
joint-state staleness.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from reaching_benchmark.geometry.chains import Chain

#: as reaching_benchmark/plants/gazebo_robot.py: still = moved less than this over this many ticks
STILL_RAD = 0.003
STILL_TICKS = 6


class KangarooRobot:
    name = "kangaroo"
    #: 2 x the largest steady offset under gravity (0.00137 rad), rounded up (SO-3's plant checks)
    tolerance = 0.005
    place_speed = 1.0

    def __init__(self, chain: Chain, link: Any) -> None:
        self.chain = chain
        self.link = link
        self.limits = chain.limits()
        self.q = np.zeros(chain.n)
        self.lag = np.zeros(chain.n)                 # target of the last tick minus where the joint is now
        self.velocity = np.zeros(chain.n)            # the velocity commanded in the last tick
        self.locked: Dict[int, float] = {}           # jammed joints and the angle each is held at
        self.read()
        self.target = self.q.copy()

    def read(self) -> np.ndarray:
        positions, velocities, _ = self.link.joint_state()
        self.q = np.array(positions[: self.chain.n], dtype=float)
        self.measured_velocity = np.array(velocities[: self.chain.n], dtype=float)
        return self.q

    def difference(self, target: Sequence[float]) -> np.ndarray:
        return np.asarray(target, dtype=float) - self.q

    def follow(self, targets: Sequence[float], time_s: float, dt: float, exact: bool = False) -> np.ndarray:
        wanted = np.array(targets, dtype=float)
        if self.locked and not exact:                # a jammed joint is held where it jammed
            for joint, angle in self.locked.items():
                wanted[joint] = angle
        self.target = np.clip(np.where(np.isfinite(wanted), wanted, self.q), self.limits[:, 0], self.limits[:, 1])
        self.velocity = (self.target - self.q) / max(float(time_s), float(dt))
        self.link.send(list(self.target), max(float(time_s), float(dt)))
        self.link.step(int(round(float(dt) / self.link.physics_step_s)))
        self.read()
        self.lag = self.target - self.q
        return self.q

    def reset(self, q: Sequence[float], speed: float = 1.0, dt: float = 0.05, settle_s: float = 1.0) -> None:
        """Move to ``q`` at up to ``speed`` rad/s and wait until the arm is there and has stopped moving."""

        goal = np.clip(np.asarray(q, dtype=float), self.limits[:, 0], self.limits[:, 1])
        recent: List[np.ndarray] = []
        for _ in range(2000):
            difference = goal - self.q
            recent = (recent + [self.q.copy()])[-STILL_TICKS:]
            still = len(recent) == STILL_TICKS and float(np.max(np.abs(recent[-1] - recent[0]))) < STILL_RAD
            if np.max(np.abs(difference)) < self.tolerance and still:
                break
            self.follow(self.q + np.clip(difference, -speed * 4 * dt, speed * 4 * dt), 4 * dt, dt)
        for _ in range(int(round(settle_s / dt))):
            self.follow(goal, 4 * dt, dt)

    def displace(self, joint: int, angle: float) -> None:
        raise NotImplementedError("a joint cannot be pushed from outside in MuJoCo here")

    def lock(self, joint: int) -> None:
        self.locked[int(joint)] = float(self.q[int(joint)])

    def unlock(self) -> None:
        self.locked.clear()

    def describe(self) -> dict:
        return {"robot": self.name, "side": self.link.side, "physics_step_s": self.link.physics_step_s,
                "joint_state_stale_max_s": self.link.stale_max_s, "joint_state_missed": self.link.missed_states,
                "tolerance": self.tolerance, "locked": sorted(self.locked)}
