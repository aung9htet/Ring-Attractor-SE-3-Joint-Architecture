"""The connection to Gazebo with the robot: this repo's TIAGo link (``reaching_benchmark.plants.gazebo_robot.RosLink``:
joint states in, arm targets out, physics in lock step through ``/gazebo/pause_physics`` and ``unpause_physics``),
with this robot's joint names and trajectory controller. Only what is named after the TIAGo is repeated here (the
start-up, the joint names of the callbacks and commands); stepping and reading are inherited unchanged. The robot is
fixed to the world, so there is no base to put back and no camera.
"""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import rospy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_srvs.srv import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from reaching_benchmark.plants.gazebo_robot import RosLink

from .chains import JOINT_NAMES

#: ur_gazebo's position trajectory controller (its ur5e_controllers.yaml), on the position interface: the effort one
#: (the default) tracked 0.06 rad off with the wrists swinging, so the arm never settled at a start pose
COMMAND_TOPIC = "/pos_joint_traj_controller/command"
JOINT_STATES_TOPIC = "/joint_states"


class ArmLink(RosLink):
    def __init__(self, physics_step_s: float = 0.001, step_timeout_s: float = 20.0) -> None:   # pylint: disable=super-init-not-called
        import threading
        self.physics_step_s = float(physics_step_s)
        self.step_timeout_s = float(step_timeout_s)
        self._lock = threading.Lock()
        self._clock = threading.Condition()
        self._sim_time_s = 0.0
        self._state: Optional[Tuple[List[float], List[float], float]] = None
        self._frame, self._frame_count, self._schedule_s, self.overshoot_s = None, 0, None, 0.0
        rospy.init_node("ring_ik", anonymous=True, disable_signals=True)
        self._command = rospy.Publisher(COMMAND_TOPIC, JointTrajectory, queue_size=1)
        rospy.Subscriber(JOINT_STATES_TOPIC, JointState, self._on_joints, queue_size=1)
        rospy.Subscriber("/clock", Clock, self._on_clock, queue_size=1)
        for name in ("/gazebo/pause_physics", "/gazebo/unpause_physics"):
            rospy.wait_for_service(name, timeout=30.0)
        self._pause = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self._unpause = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)
        self._unpause()                        # joint states come only while physics runs
        deadline = time.monotonic() + 30.0
        while self._state is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._state is None:
            raise RuntimeError("no joint states with %s from Gazebo within 30 s" % ", ".join(JOINT_NAMES))
        self._pause()

    def _on_joints(self, message: JointState) -> None:
        positions = dict(zip(message.name, message.position))
        velocities = dict(zip(message.name, message.velocity)) if message.velocity else {}
        if any(name not in positions for name in JOINT_NAMES):
            return
        with self._lock:
            self._state = ([float(positions[n]) for n in JOINT_NAMES], [float(velocities.get(n, 0.0)) for n in JOINT_NAMES],
                           message.header.stamp.to_sec())

    def send(self, positions: Sequence[float], time_s: float) -> None:
        message = JointTrajectory()
        message.header.stamp = rospy.Time.from_sec(self.sim_time_s())
        message.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in positions]
        point.time_from_start = rospy.Duration.from_sec(float(time_s))
        message.points.append(point)
        self._command.publish(message)

    def base_pose(self) -> None:
        return None

    def put_base_back(self) -> bool:
        return False                           # fixed to the world: nothing moved

    def close(self) -> None:
        """Let physics run again (the simulation is left as found)."""

        try:
            self._unpause()
        except Exception:  # noqa: BLE001
            pass
