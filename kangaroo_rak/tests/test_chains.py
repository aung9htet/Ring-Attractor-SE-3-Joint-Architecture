"""The Kangaroo arms equal PAL's URDF (in the Kangaroo image; skipped where the robot description is not installed)."""

import os
import unittest
import xml.etree.ElementTree as ET

import numpy as np

import kangaroo_rak  # noqa: F401  (registers the arms)
from kangaroo_rak.chains import KANGAROO_BASE_LINK, KANGAROO_TOOL_LINK
from reaching_benchmark.geometry import kinematics
from reaching_benchmark.geometry.chains import get_chain, workspace

URDF = ("/opt/ros/humble/share/kangaroo_mujoco/models/mjcf_data_floating_4dof_no-end-effector_no-end-effector_fixed/"
        "robot_description_formatted.urdf")
SHOULDER_UPPER = {"left": 1.4229904547193268, "right": 1.4622630704048099}   # measured in the SO-2 repo


def transform(xyz, rpy):
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    t = np.eye(4)
    t[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    t[:3, 3] = xyz
    return t


class RegistryTest(unittest.TestCase):
    def test_both_arms_are_registered_with_four_joints_and_a_position_task(self):
        from reaching_benchmark.task import default_task
        for side in ("left", "right"):
            chain = get_chain("kangaroo_%s4" % side)
            self.assertEqual(chain.n, 4)
            self.assertEqual(default_task(chain.n), "position")
            self.assertGreater(workspace(chain).radius, 0.3)


class UrdfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(URDF):
            raise unittest.SkipTest("the Kangaroo robot description is not installed here")
        with open(URDF) as f:
            text = f.read()
        root = ET.fromstring(text[:text.index("</robot>") + len("</robot>")])
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        cls.joints = {}
        for side in ("left", "right"):
            link, joints = KANGAROO_TOOL_LINK % side, []
            while link != KANGAROO_BASE_LINK:
                joints.append(by_child[link])
                link = joints[-1].find("parent").get("link")
            cls.joints[side] = list(reversed(joints))

    def urdf_tool(self, side, q):
        """The tool pose composed as the URDF defines it (independent of this repo's kinematics)."""

        pose, angles = np.eye(4), list(q)
        for joint in self.joints[side]:
            origin = joint.find("origin")
            pose = pose @ transform([float(v) for v in origin.get("xyz", "0 0 0").split()],
                                    [float(v) for v in origin.get("rpy", "0 0 0").split()])
            if joint.get("type") == "revolute":
                axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
                angle = angles.pop(0)
                k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                turn = np.eye(4)
                turn[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
                pose = pose @ turn
        return pose

    def test_tool_position_and_orientation_equal_the_urdf(self):
        rng = np.random.default_rng(20261128)
        for side in ("left", "right"):
            chain = get_chain("kangaroo_%s4" % side)
            for _ in range(25):
                q = chain.random_pose(rng)
                pose = self.urdf_tool(side, q)
                np.testing.assert_allclose(kinematics.position(chain, q), pose[:3, 3], atol=1e-4, err_msg=side)
                np.testing.assert_allclose(chain.rotation(q), pose[:3, :3], atol=1e-4, err_msg=side)

    def test_limits_equal_the_urdf_except_the_measured_shoulder(self):
        for side in ("left", "right"):
            revolute = [j for j in self.joints[side] if j.get("type") == "revolute"]
            expected = [[float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))] for j in revolute]
            expected[1][1] = SHOULDER_UPPER[side]
            np.testing.assert_allclose(get_chain("kangaroo_%s4" % side).limits(), expected, atol=1e-12, err_msg=side)


if __name__ == "__main__":
    unittest.main()
