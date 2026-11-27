"""The two 4-joint arms of PAL's Kangaroo, ``torso_link`` to ``arm_<side>_tool_link``: ``kangaroo_left4``, ``kangaroo_right4``.

The numbers are the robot's URDF (PAL's ``kangaroo_mujoco`` 4-DoF model), copied verbatim from the SO-3 repo's Kangaroo
migration (``ring_so3/chains.py`` at commit 39a3ad9 of ``origin/kangaroo-migration``), where they are tested against
the URDF. Joint 2's upper limit is the value measured on the robot in the SO-2 repo (narrower than the URDF's).

:func:`register` adds the two arms to the shared chain table (``reaching_benchmark.geometry.chains.CHAINS``) at run
time, so every controller of this repo finds them with ``get_chain``; no file outside this folder changes.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from reaching_benchmark.geometry.chains import CHAINS, Chain, Joint
from reaching_benchmark.geometry.rotations import rpy_matrix

_KANGAROO_JOINTS = (   # name, xyz, rpy, axis sign, lower, upper, velocity limit (the URDF of the robot)
    ("arm_%s_1_joint", (0.0, 0.0, 0.0), (3.1416, 0.0, 3.1416), -1, -2.6179938779914944, 2.6179938779914944, 1.95),
    ("arm_%s_2_joint", (0.03711, 0.02, -0.17011), (0.0, 1.5708, 0.0), 1, -1.1344640137963142, None, 1.95),
    ("arm_%s_3_joint", (0.15989, -0.02, -0.03711), (0.0, -1.5708, 0.0), -1, -2.6179938779914944, 2.6179938779914944, 2.35),
    ("arm_%s_4_joint", (-0.03711, -0.02, -0.17011), (3.14159, 1.5708, 0.0), 1, -1.1345, 2.4435, 2.35),
)
#: upper limit of arm_<side>_2_joint measured by SO-2 (narrower than the URDF's 2.443460952792061)
_KANGAROO_J2_UPPER = {"left": 1.4229904547193268, "right": 1.4622630704048099}
#: per side, rows ``(name, xyz, rpy, axis_sign, lower, upper, velocity)`` of joints 1 .. 4
KANGAROO_ARM = {
    side: tuple((n % side, xyz, rpy, sign, lo, _KANGAROO_J2_UPPER[side] if up is None else up, v)
                for n, xyz, rpy, sign, lo, up, v in _KANGAROO_JOINTS)
    for side in ("left", "right")
}
#: arm_<side>_fixed_joint, torso_link -> arm_<side>_base_link: xyz, rpy
KANGAROO_MOUNT = {
    "left": ((0.0, 0.105954, 0.384396), (1.3963, 3.14159, 3.14159)),
    "right": ((0.0, -0.105954, 0.384396), (1.3963, 3.14159, 0.0)),
}
KANGAROO_TOOL = ((0.35, -0.02, -0.0255), (0.0, 0.0, 0.0))     # arm_<side>_4_link -> arm_<side>_tool_link
KANGAROO_BASE_LINK = "torso_link"
KANGAROO_TOOL_LINK = "arm_%s_tool_link"
KANGAROO_MODELS: List[str] = ["kangaroo_left4", "kangaroo_right4"]


def _matrix_tuple(matrix: np.ndarray, tol: float) -> Tuple[Tuple[float, ...], ...]:
    cleaned = np.where(np.abs(matrix) < tol, 0.0, matrix)
    cleaned = np.where(np.abs(np.abs(cleaned) - 1.0) < tol, np.sign(cleaned), cleaned)
    return tuple(tuple(float(v) for v in row) for row in cleaned)


def kangaroo_chain(side: str) -> Chain:
    """The four joints of one Kangaroo arm, ``torso_link`` to ``arm_<side>_tool_link``.

    ``Joint.axis`` is x, y or z, so the URDF axes -z of joints 1 and 3 are folded: ``Rot(-z, q) = Rx(pi) Rz(q) Rx(pi)``.
    Joint angles equal the robot's; links 2, 4 and the tool frame equal the URDF's; links 1 and 3 are the URDF frames
    turned half a turn about their x axis. The URDF writes pi/2 and pi rounded (1.5708, 3.1416, 3.14159); composed,
    that leaves residuals up to ~1.2e-5, so entries within 2e-5 of 0 or +-1 are snapped."""

    if side not in KANGAROO_ARM:
        raise ValueError("side must be 'left' or 'right', got %r" % (side,))
    flip, carry, joints = rpy_matrix(np.pi, 0.0, 0.0), np.eye(3), []
    for k, (name, xyz, rpy, sign, lower, upper, velocity) in enumerate(KANGAROO_ARM[side]):
        mount_xyz, mount_rpy = KANGAROO_MOUNT[side]
        fixed = (rpy_matrix(*mount_rpy) if k == 0 else carry) @ rpy_matrix(*rpy)
        offset = mount_xyz if k == 0 else carry @ np.array(xyz)
        carry = flip if sign < 0 else np.eye(3)
        joints.append(Joint(name, "z", fixed=_matrix_tuple(fixed @ carry, 2e-5), offset=tuple(float(v) for v in offset),
                            lower=lower, upper=upper, circular=False, max_velocity=velocity))
    xyz, rpy = KANGAROO_TOOL
    return Chain("kangaroo_%s4" % side, tuple(joints), tool_fixed=_matrix_tuple(carry @ rpy_matrix(*rpy), 2e-5),
                 tool_offset=tuple(float(v) for v in carry @ np.array(xyz)),
                 description="Kangaroo %s arm, arm_%s_1 .. arm_%s_4, ending at arm_%s_tool_link" % ((side,) * 4))


def register() -> None:
    """Add the two arms to the shared chain table (idempotent)."""

    for side in ("left", "right"):
        CHAINS.setdefault("kangaroo_%s4" % side, kangaroo_chain(side))


def side_of(chain_name: str) -> str:
    return chain_name[len("kangaroo_"):-1]
