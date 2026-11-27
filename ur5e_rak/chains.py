"""The arm of the Universal Robots UR5e, ``base_link`` to ``tool0``: the chain ``ur5e``.

The numbers are the robot's URDF, as ``ur_description`` (ROS Noetic) generates it (``xacro urdf/ur5e.xacro``): each
joint's origin (xyz, rpy) and axis (local z for all six), and velocity limits. The fixed half turn
``base_link -> base_link_inertia`` is folded into joint 1, and the fixed ``wrist_3 -> flange -> tool0`` frames into the
tool frame. ``tests/test_chains.py`` compares the chain with that URDF in the image.

One decision: the URDF allows two full turns (+-2 pi) on every joint but the elbow. Here every joint is limited to one
turn (+-pi), as the elbow is, so that each angle has one place on its joint ring; the test pairs and every reach keep
to that range.

:func:`register` adds the arm to the shared chain table (``reaching_benchmark.geometry.chains.CHAINS``) at run time, so
every part of this repo finds it with ``get_chain("ur5e")``; no file outside this folder changes.
"""

from __future__ import annotations

import numpy as np

from reaching_benchmark.geometry.chains import CHAINS, Chain, Joint
from reaching_benchmark.geometry.rotations import rpy_matrix

PI = float(np.pi)
CHAIN_NAME = "ur5e"
BASE_LINK, TOOL_LINK = "base_link", "tool0"
#: name, origin xyz (m), origin rpy (rad), lower, upper (rad, one turn), velocity limit (rad/s): the URDF's values
ARM = (
    ("shoulder_pan_joint", (0.0, 0.0, 0.1625), (0.0, 0.0, 0.0), -PI, PI, 3.141592653589793),
    ("shoulder_lift_joint", (0.0, 0.0, 0.0), (1.570796327, 0.0, 0.0), -PI, PI, 3.141592653589793),
    ("elbow_joint", (-0.425, 0.0, 0.0), (0.0, 0.0, 0.0), -PI, PI, 3.141592653589793),
    ("wrist_1_joint", (-0.3922, 0.0, 0.1333), (0.0, 0.0, 0.0), -PI, PI, 3.141592653589793),
    ("wrist_2_joint", (0.0, -0.0997, -2.044881182297852e-11), (1.570796327, 0.0, 0.0), -PI, PI, 3.141592653589793),
    ("wrist_3_joint", (0.0, 0.0996, -2.042830148012698e-11), (1.570796326589793, 3.141592653589793, 3.141592653589793),
     -PI, PI, 3.141592653589793),
)
#: base_link -> base_link_inertia (fixed), folded into joint 1
BASE = ((0.0, 0.0, 0.0), (0.0, 0.0, 3.141592653589793))
#: wrist_3_link -> flange -> tool0 (fixed), the tool frame
TOOL = (((0.0, 0.0, 0.0), (0.0, -1.5707963267948966, -1.5707963267948966)),
        ((0.0, 0.0, 0.0), (1.5707963267948966, 0.0, 1.5707963267948966)))
JOINT_NAMES = tuple(row[0] for row in ARM)


def _matrix_tuple(matrix: np.ndarray, tol: float = 1e-8):
    # the URDF writes pi/2 as 1.570796327: snap entries within 1e-8 of 0 or +-1
    cleaned = np.where(np.abs(matrix) < tol, 0.0, matrix)
    cleaned = np.where(np.abs(np.abs(cleaned) - 1.0) < tol, np.sign(cleaned), cleaned)
    return tuple(tuple(float(v) for v in row) for row in cleaned)


def chain() -> Chain:
    base = rpy_matrix(*BASE[1])
    joints = []
    for k, (name, xyz, rpy, lower, upper, velocity) in enumerate(ARM):
        fixed = (base if k == 0 else np.eye(3)) @ rpy_matrix(*rpy)
        offset = base @ np.array(xyz) if k == 0 else np.array(xyz)
        joints.append(Joint(name, "z", fixed=_matrix_tuple(fixed), offset=tuple(float(v) for v in offset), lower=lower,
                            upper=upper, circular=False, max_velocity=velocity))
    tool = rpy_matrix(*TOOL[0][1]) @ rpy_matrix(*TOOL[1][1])
    return Chain(CHAIN_NAME, tuple(joints), tool_fixed=_matrix_tuple(tool), tool_offset=(0.0, 0.0, 0.0),
                 description="Universal Robots UR5e, shoulder_pan .. wrist_3, ending at tool0")


def register() -> None:
    CHAINS.setdefault(CHAIN_NAME, chain())
