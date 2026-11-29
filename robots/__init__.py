"""The robots every controller is measured on, one folder each: ``robots/<robot>/robot.yaml`` (and its ``docker/``).

A ``robot.yaml`` lists the robot's arms. Each arm is its URDF chain: a fixed base frame, then per joint its origin
(``xyz``, ``rpy``), axis and axis sign, limits and velocity limit, then the fixed tool frames. Every arm gives one
chain per number of joints in ``dofs``, named ``<arm>_<n>_dof`` (``tiago_7_dof``): its first n joints, ending at the
next joint's origin (``shorter: next_joint_origin``) or at the same tool (``keep_tool``). ``legacy`` names the same
chain as the paper's stored results do (``tiago7``); both names are registered.

:func:`register` adds every chain to the shared table (``reaching_benchmark.geometry.chains.CHAINS``), so every
controller finds it with ``get_chain``. Adding a robot: a folder with its ``robot.yaml`` (and ``docker/`` if it needs
its own image); nothing else changes. Built exactly as the arms of the paper's runs were (same operations, same
order), so the chains are the same to the last bit.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from reaching_benchmark.geometry.chains import CHAINS, Chain, Joint
from reaching_benchmark.geometry.rotations import rpy_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
FLIP = None            # rpy_matrix(pi, 0, 0), made on first use (Rot(-z, q) = Rx(pi) Rz(q) Rx(pi))


def robots() -> Dict[str, Dict[str, Any]]:
    """Every ``robot.yaml``, by robot name."""

    out = {}
    for name in sorted(os.listdir(HERE)):
        path = os.path.join(HERE, name, "robot.yaml")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as stream:
                out[name] = yaml.safe_load(stream)
    return out


def _snap(matrix: np.ndarray, tol: float) -> Tuple[Tuple[float, ...], ...]:
    """Entries within ``tol`` of 0 or +-1 set to it: the URDF writes pi/2 and pi rounded."""

    cleaned = np.where(np.abs(matrix) < tol, 0.0, matrix)
    cleaned = np.where(np.abs(np.abs(cleaned) - 1.0) < tol, np.sign(cleaned), cleaned)
    return tuple(tuple(float(v) for v in row) for row in cleaned)


def build_chain(arm: Dict[str, Any], n: int, name: str) -> Chain:
    """The first ``n`` joints of ``arm`` (one entry of a robot.yaml's ``arms``) as a chain."""

    global FLIP
    if FLIP is None:
        FLIP = rpy_matrix(np.pi, 0.0, 0.0)
    joints_spec = arm["joints"]
    if not 1 <= n <= len(joints_spec):
        raise ValueError("%s has %d joints, not %d" % (arm["description"], len(joints_spec), n))
    tol = float(arm["snap"])
    base_xyz, base_rpy = arm["base"]["xyz"], arm["base"]["rpy"]
    base = rpy_matrix(*base_rpy) if any(base_rpy) else None
    carry: Optional[np.ndarray] = None          # the half turn a flipped axis leaves for the next frame
    joints: List[Joint] = []
    for k, spec in enumerate(joints_spec[:n]):
        turn = rpy_matrix(*spec["rpy"])
        xyz = np.array(spec["xyz"], dtype=float)
        if k == 0 and base is not None:
            fixed, offset = base @ turn, np.array(base_xyz, dtype=float) + base @ xyz
        elif carry is not None:
            fixed, offset = carry @ turn, carry @ xyz
        else:
            fixed, offset = turn, xyz
        carry = FLIP if int(spec.get("sign", 1)) < 0 else None
        if carry is not None:
            fixed = fixed @ carry
        joints.append(Joint(spec["name"], spec["axis"], fixed=_snap(fixed, tol), offset=tuple(float(v) for v in offset),
                            lower=float(spec["lower"]), upper=float(spec["upper"]), circular=bool(spec["circular"]),
                            max_velocity=float(spec["velocity"])))
    if n < len(joints_spec) and arm["shorter"] == "next_joint_origin":
        xyz = np.array(joints_spec[n]["xyz"], dtype=float)
        return Chain(name, tuple(joints), tool_offset=tuple(float(v) for v in (carry @ xyz if carry is not None else xyz)),
                     description="%s: its first %d joints, ending at the origin of %s" % (arm["description"], n, joints_spec[n]["name"]))
    tool, tool_xyz = None, np.zeros(3)
    for frame in arm["tool"]:
        turn = rpy_matrix(*frame["rpy"])
        tool_xyz = np.array(frame["xyz"], dtype=float) if tool is None else tool_xyz + tool @ np.array(frame["xyz"], dtype=float)
        tool = turn if tool is None else tool @ turn
    if carry is not None:
        tool, tool_xyz = carry @ tool, carry @ tool_xyz
    description = arm["description"] if n == len(joints_spec) else "%s: its first %d joints" % (arm["description"], n)
    return Chain(name, tuple(joints), tool_fixed=_snap(tool, tol), tool_offset=tuple(float(v) for v in tool_xyz),
                 description=description)


def chains(legacy: bool = False) -> Dict[str, Chain]:
    """Every chain of every robot, by its name (``legacy``: by the names the paper's stored results use)."""

    out = {}
    for robot in robots().values():
        for key, arm in robot["arms"].items():
            for n in arm["dofs"]:
                name = arm["legacy"][n] if legacy else "%s_%d_dof" % (key, n)
                out[name] = build_chain(arm, int(n), name)
    return out


def register() -> None:
    """Add every chain to the shared table under its name and its legacy name (idempotent)."""

    for table in (chains(), chains(legacy=True)):
        for name, chain in table.items():
            CHAINS.setdefault(name, chain)


#: legacy name -> name, and back
LEGACY = {}
for _robot in robots().values():
    for _key, _arm in _robot["arms"].items():
        for _n in _arm["dofs"]:
            LEGACY[_arm["legacy"][_n]] = "%s_%d_dof" % (_key, _n)
CURRENT_TO_LEGACY = {v: k for k, v in LEGACY.items()}
