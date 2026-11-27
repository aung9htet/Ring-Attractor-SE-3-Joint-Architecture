"""The arm of the Franka Research 3, ``fr3_link0`` to the flange ``fr3_link8``: the chain ``fr3``.

The numbers are the robot's URDF, as ``franka_description`` 0.10.1 (ROS Noetic) generates it
(``xacro robots/fr3/fr3.urdf.xacro hand:=false``): each joint's origin (xyz, rpy), its axis (local z for all seven),
limits and velocity limits. ``tests/test_chains.py`` compares the chain with that URDF in the image.

:func:`register` adds the arm to the shared chain table (``reaching_benchmark.geometry.chains.CHAINS``) at run time, so
every part of this repo finds it with ``get_chain("fr3")``; no file outside this folder changes.
"""

from __future__ import annotations

import numpy as np

from reaching_benchmark.geometry.chains import CHAINS, Chain, Joint
from reaching_benchmark.geometry.rotations import rpy_matrix

H = float(np.pi / 2.0)
CHAIN_NAME = "fr3"
BASE_LINK, TOOL_LINK = "fr3_link0", "fr3_link8"
#: name, origin xyz (m), origin rpy (rad), lower, upper (rad), velocity limit (rad/s): the URDF's values
ARM = (
    ("fr3_joint1", (0.0, 0.0, 0.333), (0.0, 0.0, 0.0), -2.3093, 2.3093, 2.0),
    ("fr3_joint2", (0.0, 0.0, 0.0), (-H, 0.0, 0.0), -1.5133, 1.5133, 1.0),
    ("fr3_joint3", (0.0, -0.316, 0.0), (H, 0.0, 0.0), -2.4937, 2.4937, 1.5),
    ("fr3_joint4", (0.0825, 0.0, 0.0), (H, 0.0, 0.0), -2.7478, -0.4461, 1.25),
    ("fr3_joint5", (-0.0825, 0.384, 0.0), (-H, 0.0, 0.0), -2.48, 2.48, 3.0),
    ("fr3_joint6", (0.0, 0.0, 0.0), (H, 0.0, 0.0), 0.8521, 4.2094, 1.5),
    ("fr3_joint7", (0.088, 0.0, 0.0), (H, 0.0, 0.0), -2.6895, 2.6895, 3.0),
)
#: fr3_joint8 (fixed): fr3_link7 -> fr3_link8, the flange
TOOL = ((0.0, 0.0, 0.107), (0.0, 0.0, 0.0))
JOINT_NAMES = tuple(row[0] for row in ARM)


def _matrix_tuple(matrix: np.ndarray, tol: float = 1e-12):
    cleaned = np.where(np.abs(matrix) < tol, 0.0, matrix)
    cleaned = np.where(np.abs(np.abs(cleaned) - 1.0) < tol, np.sign(cleaned), cleaned)
    return tuple(tuple(float(v) for v in row) for row in cleaned)


def chain() -> Chain:
    joints = tuple(Joint(name, "z", fixed=_matrix_tuple(rpy_matrix(*rpy)), offset=tuple(xyz), lower=lower, upper=upper,
                         circular=False, max_velocity=velocity) for name, xyz, rpy, lower, upper, velocity in ARM)
    xyz, rpy = TOOL
    return Chain(CHAIN_NAME, joints, tool_fixed=_matrix_tuple(rpy_matrix(*rpy)), tool_offset=tuple(xyz),
                 description="Franka Research 3, fr3_joint1 .. fr3_joint7, ending at the flange fr3_link8")


def register() -> None:
    CHAINS.setdefault(CHAIN_NAME, chain())
