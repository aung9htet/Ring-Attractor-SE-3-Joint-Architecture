"""Where every visual part of TIAGo is, for one joint pose (model image: ROS Noetic, xacro, urdf_parser_py).

The robot description is the one Gazebo uses (``docker/run.bash``: ``arm:=true end_effector:=pal-hey5
ft_sensor:=schunk-ft``). Each mesh is copied to ``outputs/fig7/tiago_scene/meshes/`` (``render`` reads it there) and its
place is written to ``robots/tiago/workspace/scene.json``. Three checks stop the step if they fail:

* the arm's chain (``benchmark.geometry``) and the description put the hand in the same place, at 21 poses;
* ``torso_lift_link``, the frame of every result, only moves up from ``base_footprint`` (no turn), so the robot's
  front is the results' +x;
* every part has a sensible size and place (a wrong unit would show here).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from analysis.common import REPO
from benchmark.geometry import kinematics
from benchmark.geometry.chains import get_chain, workspace
from benchmark.targets import pose_pairs

XACRO_ARGS = ["arm:=true", "end_effector:=pal-hey5", "ft_sensor:=schunk-ft"]
OUT = os.path.join(REPO, "robots", "tiago", "workspace")
MESHES = os.path.join(REPO, "outputs", "fig7", "tiago_scene", "meshes")
#: the pose drawn: the arm at the start of the first stored test target (as in Fig. 1), everything else at zero
TORSO_LIFT_M = 0.0
ROS = "source /opt/ros/noetic/setup.bash; source /tiago_public_ws/devel/setup.bash; "


def arm_pose() -> np.ndarray:
    return pose_pairs(get_chain("tiago7"), 1)[0].start


def rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz: Any, angles: Any) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rpy(*(angles or (0.0, 0.0, 0.0)))
    out[:3, 3] = xyz or (0.0, 0.0, 0.0)
    return out


def motion(joint: Any, value: float) -> np.ndarray:
    """The joint's own motion by ``value`` (rad or m) about or along its axis."""

    out = np.eye(4)
    if joint.type not in ("revolute", "continuous", "prismatic"):
        return out
    axis = np.asarray(joint.axis if joint.axis is not None else (1.0, 0.0, 0.0), dtype=float)
    axis = axis / np.linalg.norm(axis)
    if joint.type in ("revolute", "continuous"):
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        out[:3, :3] = np.eye(3) + np.sin(value) * k + (1 - np.cos(value)) * k @ k
    elif joint.type == "prismatic":
        out[:3, 3] = value * axis
    return out


def link_poses(robot: Any, values: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Every link's pose in ``base_footprint`` (the root); mimic joints follow their leader."""

    def value(joint: Any) -> float:
        if joint.mimic is not None:
            return (joint.mimic.multiplier or 1.0) * values.get(joint.mimic.joint, 0.0) + (joint.mimic.offset or 0.0)
        return values.get(joint.name, 0.0)

    poses = {robot.get_root(): np.eye(4)}
    pending = list(robot.joints)
    while pending:
        later = []
        for joint in pending:
            if joint.parent in poses:
                origin = joint.origin
                poses[joint.child] = poses[joint.parent] @ transform(origin.xyz if origin else None,
                                                                     origin.rpy if origin else None) @ motion(joint, value(joint))
            else:
                later.append(joint)
        if len(later) == len(pending):
            raise SystemExit("links not connected to the root: %s" % [j.child for j in later])
        pending = later
    return poses


def read_stl(path: str) -> np.ndarray:
    """The vertices of a binary STL, (3·triangles, 3)."""

    with open(path, "rb") as stream:
        stream.seek(80)
        count = int(np.frombuffer(stream.read(4), dtype="<u4")[0])
        data = np.frombuffer(stream.read(50 * count), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    if os.path.getsize(path) != 84 + 50 * count:
        raise SystemExit("%s is not a binary STL" % path)
    return data["v"].reshape(-1, 3).astype(float)


def package_path(uri: str) -> str:
    package, rest = uri[len("package://"):].split("/", 1)
    root = subprocess.run(["bash", "-c", ROS + "rospack find " + package], capture_output=True, text=True, check=True).stdout.strip()
    return os.path.join(root, rest)


def colour(robot: Any, visual: Any) -> Optional[List[float]]:
    material = visual.material
    if material is None:
        return None
    if material.color is not None:
        return [float(v) for v in material.color.rgba]
    for known in robot.materials:
        if known.name == material.name and known.color is not None:
            return [float(v) for v in known.color.rgba]
    return None


def main() -> int:
    from urdf_parser_py.urdf import URDF

    xacro = ROS + "xacro $(rospack find tiago_description)/robots/tiago.urdf.xacro " + " ".join(XACRO_ARGS)
    text = subprocess.run(["bash", "-c", xacro], capture_output=True, text=True, check=True).stdout
    stderr, sys.stderr = sys.stderr, open(os.devnull, "w")             # urdf_parser_py lists every tag it skips
    try:
        robot = URDF.from_xml_string(text)
    finally:
        sys.stderr.close()
        sys.stderr = stderr
    chain = get_chain("tiago7")
    names = ["arm_%d_joint" % (k + 1) for k in range(7)]

    # check 1: the chain and the description agree on the hand, at the drawn pose and 20 others
    rng = np.random.default_rng(7)
    poses = [arm_pose()] + [chain.random_pose(rng) for _ in range(20)]
    worst_m = worst_rad = 0.0
    for q in poses:
        links = link_poses(robot, dict(zip(names, q), torso_lift_joint=TORSO_LIFT_M))
        hand = np.linalg.inv(links["torso_lift_link"]) @ links["arm_tool_link"]
        worst_m = max(worst_m, float(np.linalg.norm(hand[:3, 3] - kinematics.position(chain, q))))
        turn = (np.trace(hand[:3, :3].T @ chain.rotation(q)) - 1.0) / 2.0
        worst_rad = max(worst_rad, float(np.arccos(np.clip(turn, -1.0, 1.0))))
    print("check 1, chain against description, %d poses: hand at most %.2e m and %.2e rad apart" % (len(poses), worst_m, worst_rad))
    if worst_m > 1e-4 or worst_rad > 1e-4:
        raise SystemExit("the arm's chain and the robot description disagree")

    links = link_poses(robot, dict(zip(names, arm_pose()), torso_lift_joint=TORSO_LIFT_M))
    torso = links["torso_lift_link"]
    yaw = float(np.degrees(np.arctan2(torso[1, 0], torso[0, 0])))
    print("check 2, torso_lift_link in base_footprint: turned by %.2e, yaw %.3f deg, at %s m"
          % (abs(torso[2, 2] - 1.0), yaw, np.round(torso[:3, 3], 4).tolist()))
    if abs(torso[2, 2] - 1.0) > 1e-9 or abs(yaw) > 1e-6:
        raise SystemExit("torso_lift_link is turned against base_footprint: the robot's front is not the results' +x")

    if os.path.isdir(MESHES):
        shutil.rmtree(MESHES)
    os.makedirs(MESHES)
    os.makedirs(OUT, exist_ok=True)
    visuals, skipped, low, high = [], [], np.full(3, np.inf), np.full(3, -np.inf)
    for link in robot.links:
        for k, visual in enumerate(link.visuals or []):
            where = links[link.name] @ transform(visual.origin.xyz if visual.origin else None, visual.origin.rpy if visual.origin else None)
            geometry, kind = visual.geometry, type(visual.geometry).__name__
            entry: Dict[str, Any] = {"link": link.name, "kind": kind.lower(), "transform": np.round(where, 12).tolist(),
                                     "rgba": colour(robot, visual), "material": visual.material.name if visual.material else None}
            if kind == "Mesh":
                if not geometry.filename.lower().endswith(".stl"):
                    skipped.append(geometry.filename)
                    continue
                source = package_path(geometry.filename)
                name = "%02d_%s_%s" % (len(visuals), link.name, os.path.basename(source))
                shutil.copyfile(source, os.path.join(MESHES, name))
                scale = np.asarray(geometry.scale if geometry.scale else (1.0, 1.0, 1.0), dtype=float)
                points = (where[:3, :3] @ (read_stl(source) * scale).T).T + where[:3, 3]
                entry.update(file=name, uri=geometry.filename, scale=scale.tolist())
            elif kind == "Box":
                entry.update(size=[float(v) for v in geometry.size])
                points = (where[:3, :3] @ (np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * entry["size"] / 2).T).T + where[:3, 3]
            elif kind == "Cylinder":
                entry.update(radius=float(geometry.radius), length=float(geometry.length))
                points = where[None, :3, 3]
            elif kind == "Sphere":
                entry.update(radius=float(geometry.radius))
                points = where[None, :3, 3]
            else:
                skipped.append("%s (%s)" % (link.name, kind))
                continue
            size = points.max(axis=0) - points.min(axis=0)
            if kind == "Mesh" and (size.max() > 1.5 or size.max() < 0.005):
                raise SystemExit("check 3: %s is %.3f m across (a wrong unit or scale?)" % (entry["file"], size.max()))
            low, high = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
            entry["box_m"] = [np.round(points.min(axis=0), 4).tolist(), np.round(points.max(axis=0), 4).tolist()]
            visuals.append(entry)
    print("check 3, every part: %d drawn (%d meshes), skipped %s; the robot spans %s to %s m"
          % (len(visuals), sum(v["kind"] == "mesh" for v in visuals), skipped, np.round(low, 3).tolist(), np.round(high, 3).tolist()))
    if (np.abs(low[:2]) > 1.2).any() or (np.abs(high[:2]) > 1.2).any() or low[2] < -0.01 or high[2] > 2.0:
        raise SystemExit("check 3: the robot is not where a TIAGo stands")

    ball = workspace(chain)
    body = {name: links[name] for name in ("base_link", "torso_fixed_link", "torso_lift_link", "head_2_link")}
    scene = {
        "about": "TIAGo for draft Fig. 7 (python -m analysis.workspace scene): every visual part's pose in base_footprint "
                 "(m), for the joint values below. Pictures, not results.",
        "xacro_args": XACRO_ARGS, "joints": dict(zip(names, np.round(arm_pose(), 12).tolist()), torso_lift_joint=TORSO_LIFT_M),
        "torso_lift_link": np.round(torso, 12).tolist(), "front": "+x of base_footprint and of torso_lift_link",
        "ball": {"centre_torso_m": ball.centre.tolist(), "centre_world_m": (torso[:3, :3] @ ball.centre + torso[:3, 3]).tolist(),
                 "radius_m": ball.radius},
        "hand_world_m": (torso @ np.r_[kinematics.position(chain, arm_pose()), 1.0])[:3].tolist(),
        "checks": {"chain_vs_description": {"poses": len(poses), "max_position_m": worst_m, "max_rotation_rad": worst_rad},
                   "torso_yaw_deg": yaw},
        "robot_box_m": [low.tolist(), high.tolist()], "skipped": skipped, "visuals": visuals,
        "body_links_world": {name: np.round(pose, 12).tolist() for name, pose in body.items()}}
    with open(os.path.join(OUT, "scene.json"), "w", encoding="utf-8") as stream:
        json.dump(scene, stream, indent=1)
    print("wrote %s and %d meshes to %s" % (os.path.relpath(os.path.join(OUT, "scene.json"), REPO), len(os.listdir(MESHES)),
                                            os.path.relpath(MESHES, REPO)))
    return 0
