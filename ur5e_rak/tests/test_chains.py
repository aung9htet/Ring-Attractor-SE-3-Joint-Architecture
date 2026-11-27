"""The arm equals the robot's URDF, generated from its ROS package with xacro (in the robot's image; skipped elsewhere)."""

import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET

import numpy as np

import ur5e_rak  # noqa: F401  (registers the arm)
from ur5e_rak import chains
from reaching_benchmark.geometry import kinematics
from reaching_benchmark.geometry.chains import get_chain
from reaching_benchmark.geometry.rotations import rpy_matrix
from reaching_benchmark.task import default_task

XACRO = "$(rospack find ur_description)/urdf/ur5e.xacro"


def transform(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = rpy_matrix(*rpy)
    t[:3, 3] = xyz
    return t


class ChainTest(unittest.TestCase):
    def test_registered_and_asked_for_the_pose(self):
        chain = get_chain(chains.CHAIN_NAME)
        self.assertEqual(chain.n, len(chains.JOINT_NAMES))
        self.assertEqual(default_task(chain.n), "pose")

    def test_equals_the_urdf(self):
        if shutil.which("xacro") is None or shutil.which("rospack") is None:
            self.skipTest("the robot's ROS package is not installed here")
        text = subprocess.run(["bash", "-c", "xacro " + XACRO], check=True, capture_output=True, text=True).stdout
        root = ET.fromstring(text)
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        link, joints = chains.TOOL_LINK, []
        while link != chains.BASE_LINK:
            joints.append(by_child[link])
            link = joints[-1].find("parent").get("link")
        joints.reverse()
        chain = get_chain(chains.CHAIN_NAME)
        revolute = [j for j in joints if j.get("type") == "revolute"]
        self.assertEqual([j.get("name") for j in revolute], list(chains.JOINT_NAMES))
        for joint, (lower, upper) in zip(revolute, chain.limits()):
            limit = joint.find("limit")
            self.assertLessEqual(float(limit.get("lower")) - 1e-9, lower)      # equal, or narrowed (README)
            self.assertGreaterEqual(float(limit.get("upper")) + 1e-9, upper)
        rng = np.random.default_rng(20261128)
        for _ in range(25):
            q, angles, pose = chain.random_pose(rng), None, np.eye(4)
            angles = list(q)
            for joint in joints:
                origin = joint.find("origin")
                pose = pose @ transform([float(v) for v in origin.get("xyz", "0 0 0").split()],
                                        [float(v) for v in origin.get("rpy", "0 0 0").split()])
                if joint.get("type") == "revolute":
                    self.assertEqual([float(v) for v in joint.find("axis").get("xyz").split()], [0.0, 0.0, 1.0])
                    pose = pose @ transform((0, 0, 0), (0, 0, angles.pop(0)))
            np.testing.assert_allclose(kinematics.position(chain, q), pose[:3, 3], atol=1e-7)    # pi/2 written 1.570796327
            np.testing.assert_allclose(chain.rotation(q), pose[:3, :3], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
