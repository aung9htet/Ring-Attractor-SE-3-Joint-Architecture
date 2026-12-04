"""TIAGo drawn by MuJoCo for draft Fig. 7 (Kangaroo image: MuJoCo, OSMesa; ``python -m analysis.workspace render``).

Reads ``robots/tiago/workspace/scene.json`` and the meshes ``scene`` copied, builds a model of fixed parts only, and
draws it from a camera that fits the reach ball and the robot. Writes, to ``robots/tiago/workspace/``: the picture
(``tiago_rgb.png``), its depth (``tiago_depth.npz``, m along the view; 0 where nothing is drawn) and the camera
(``camera.json``: eye, forward, up, vertical field of view, size). ``analysis/workspace/sphere.py`` projects with these.

Check (stops the step if it fails): MuJoCo draws small balls at known points (the hand, the ball's centre and its
six extreme points); each must be where the camera puts it, within 1 pixel, and at its depth, within 5 mm.
``check.png`` shows them.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from analysis.workspace.scene import MESHES, OUT
from analysis.workspace.sphere import project

WIDTH, HEIGHT = 1600, 1280
FOVY_DEG = 30.0
#: where the camera looks from: degrees around from the robot's front (towards its left), and above the horizontal
VIEW_AZIMUTH_DEG = -55.0
VIEW_ELEVATION_DEG = 20.0
MARGIN = 1.04
#: colours where the description has none, or where TIAGo looks different (by link name prefix)
COLOURS = {"base": (0.92, 0.92, 0.92, 1), "torso_fixed": (0.92, 0.92, 0.92, 1), "torso_lift": (0.92, 0.92, 0.92, 1),
           "head": (0.92, 0.92, 0.92, 1), "arm": (0.16, 0.16, 0.17, 1), "wrist": (0.25, 0.25, 0.26, 1),
           "hand": (0.20, 0.20, 0.21, 1)}
ORANGE_RING = ("base_ring",)
MARKER = (1.0, 0.0, 1.0, 1.0)


def rgba(visual: Dict[str, Any]) -> Tuple[float, ...]:
    if any(key in (visual.get("file") or "") for key in ORANGE_RING):
        return (0.85, 0.49, 0.17, 1.0)
    for prefix, value in COLOURS.items():
        if visual["link"].startswith(prefix):
            return value
    return tuple(visual["rgba"]) if visual["rgba"] else (0.6, 0.6, 0.6, 1.0)


def quaternion(rotation: np.ndarray) -> List[float]:
    import mujoco
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.ascontiguousarray(rotation, dtype=float).reshape(-1))
    return out.tolist()


def model_xml(scene: Dict[str, Any]) -> str:
    assets, geoms = [], []
    for k, visual in enumerate(scene["visuals"]):
        where = np.array(visual["transform"])
        pose = 'pos="%s" quat="%s"' % (" ".join("%.9f" % v for v in where[:3, 3]), " ".join("%.12f" % v for v in quaternion(where[:3, :3])))
        colour = 'rgba="%s"' % " ".join("%.3f" % v for v in rgba(visual))
        kind = visual["kind"]
        if kind == "mesh":
            assets.append('<mesh name="m%d" file="%s" scale="%s"/>' % (k, os.path.join(MESHES, visual["file"]),
                                                                    " ".join("%g" % v for v in visual["scale"])))
            geoms.append('<geom type="mesh" mesh="m%d" %s %s/>' % (k, pose, colour))
        elif kind == "box":
            geoms.append('<geom type="box" size="%s" %s %s/>' % (" ".join("%g" % (v / 2) for v in visual["size"]), pose, colour))
        elif kind == "cylinder":
            geoms.append('<geom type="cylinder" size="%g %g" %s %s/>' % (visual["radius"], visual["length"] / 2, pose, colour))
        elif kind == "sphere":
            geoms.append('<geom type="sphere" size="%g" %s %s/>' % (visual["radius"], pose, colour))
    return """<mujoco model="tiago_fig7">
  <compiler angle="radian"/>
  <option gravity="0 0 0"/>
  <statistic extent="2" center="0 0 0.8"/>
  <visual>
    <global fovy="%g" offwidth="%d" offheight="%d"/>
    <map znear="0.01" zfar="40"/>
    <quality shadowsize="0" offsamples="8"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.42 0.42 0.42" specular="0.05 0.05 0.05"/>
    <rgba haze="1 1 1 1"/>
  </visual>
  <default><geom contype="0" conaffinity="0" density="0" material="matte"/></default>
  <asset>
    <material name="matte" specular="0.25" shininess="0.3"/>
    %s
  </asset>
  <worldbody>
    <light directional="true" dir="-0.4 0.5 -1" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1" castshadow="false"/>
    <light directional="true" dir="0.6 -0.3 -0.6" diffuse="0.2 0.2 0.2" specular="0 0 0" castshadow="false"/>
    %s
  </worldbody>
</mujoco>""" % (FOVY_DEG, WIDTH, HEIGHT, "\n    ".join(assets), "\n    ".join(geoms))


def camera_for(scene: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    """Where the free camera looks at, and how far away, so that the ball and the robot fill the picture."""

    centre, radius = np.array(scene["ball"]["centre_world_m"]), float(scene["ball"]["radius_m"])
    low, high = (np.array(v) for v in scene["robot_box_m"])
    corners = np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T
    sphere = centre + radius * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / math.sqrt(3) * 1.0
    around = centre + radius * np.vstack([np.eye(3), -np.eye(3)])
    points = np.vstack([corners, sphere, around])
    a, e = math.radians(VIEW_AZIMUTH_DEG + 180.0), math.radians(VIEW_ELEVATION_DEG)
    towards = -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])   # from the eye to the look point
    left = np.cross([0.0, 0.0, 1.0], towards)
    left /= np.linalg.norm(left)
    up = np.cross(towards, left)
    look = sum(0.5 * ((points @ d).min() + (points @ d).max()) * d for d in (towards, left, up))
    tall = math.tan(math.radians(FOVY_DEG) / 2.0)
    wide = tall * WIDTH / HEIGHT
    seen = points - look
    # the ball's outline is wider than its extreme points: pad by its radius around the centre
    rim = np.array([centre - look])
    distance = MARGIN * max(float((np.abs(seen @ left) / wide - seen @ towards).max()),
                            float((np.abs(seen @ up) / tall - seen @ towards).max()),
                            float(((np.abs(rim @ left) + radius / math.cos(math.atan(wide))) / wide - rim @ towards).max()),
                            float(((np.abs(rim @ up) + radius / math.cos(math.atan(tall))) / tall - rim @ towards).max()))
    return look, distance


def main() -> int:
    import cv2
    import mujoco

    with open(os.path.join(OUT, "scene.json"), encoding="utf-8") as stream:
        scene = json.load(stream)
    model = mujoco.MjModel.from_xml_string(model_xml(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    look, distance = camera_for(scene)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = look
    camera.distance, camera.azimuth, camera.elevation = distance, VIEW_AZIMUTH_DEG + 180.0, -VIEW_ELEVATION_DEG
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.update_scene(data, camera)
    views = renderer.scene.camera
    seen = {"eye": (0.5 * (np.array(views[0].pos) + np.array(views[1].pos))).tolist(),
            "forward": np.array(views[0].forward, dtype=float).tolist(), "up": np.array(views[0].up, dtype=float).tolist(),
            "fovy_deg": FOVY_DEG, "size": [WIDTH, HEIGHT], "lookat": look.tolist(), "distance_m": distance,
            "azimuth_deg_from_front": VIEW_AZIMUTH_DEG, "elevation_deg": VIEW_ELEVATION_DEG}
    picture = renderer.render().copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    drawn = depth < 0.9 * model.vis.map.zfar * model.stat.extent
    depth = np.where(drawn, depth, 0.0).astype(np.float32)

    # the check: balls at known points, drawn by MuJoCo, against the camera's projection
    centre, radius = np.array(scene["ball"]["centre_world_m"]), float(scene["ball"]["radius_m"])
    points = np.vstack([np.array(scene["hand_world_m"]), centre, centre + radius * np.vstack([np.eye(3), -np.eye(3)])])
    names = ["hand", "centre", "+x", "+y", "+z", "-x", "-y", "-z"]
    size = 0.012
    pixel, along = project(points, seen)
    check, results = picture.copy(), []
    for name, point, at, z in zip(names, points, pixel, along):
        renderer.update_scene(data, camera)
        mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, size), point,
                            np.eye(3).reshape(-1), np.array(MARKER, dtype=np.float32))
        renderer.scene.geoms[renderer.scene.ngeom].emission = 1.0
        renderer.scene.ngeom += 1
        marked = renderer.render().astype(int)
        ball = (np.abs(marked - picture.astype(int)).sum(axis=2) > 60) & (np.minimum(marked[..., 0], marked[..., 2]) - marked[..., 1] > 120)
        if ball.sum() < 12:
            results.append({"point": name, "seen": False})
            continue
        rows, cols = np.nonzero(ball)
        centroid = np.array([cols.mean() + 0.5, rows.mean() + 0.5])
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera)
        mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, size), point,
                            np.eye(3).reshape(-1), np.array(MARKER, dtype=np.float32))
        renderer.scene.ngeom += 1
        marked_depth = renderer.render()
        renderer.disable_depth_rendering()
        front = float(marked_depth[int(round(centroid[1] - 0.5)), int(round(centroid[0] - 0.5))])
        results.append({"point": name, "seen": True, "pixel": at.tolist(), "drawn": centroid.tolist(),
                        "pixels_apart": float(np.linalg.norm(at - centroid)), "depth_m": float(z), "drawn_front_m": front,
                        "depth_apart_m": abs(front - (float(z) - size))})
        check[ball] = (255, 0, 255)
    print("camera check (MuJoCo's balls against the projection):")
    for r in results:
        print("  %-7s %s" % (r["point"], "hidden behind the robot" if not r["seen"] else
                             "%.2f px apart, depth %.1f mm apart" % (r["pixels_apart"], 1000 * r["depth_apart_m"])))
    visible = [r for r in results if r["seen"]]
    if len(visible) < 5 or max(r["pixels_apart"] for r in visible) > 1.0 or max(r["depth_apart_m"] for r in visible) > 0.005:
        raise SystemExit("the camera check failed")
    seen["check"] = results
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "tiago_rgb.png"), cv2.cvtColor(np.dstack([picture, np.where(drawn, 255, 0).astype(np.uint8)]),
                                                                 cv2.COLOR_RGBA2BGRA))
    np.savez_compressed(os.path.join(OUT, "tiago_depth.npz"), depth=depth)
    cv2.imwrite(os.path.join(OUT, "check.png"), cv2.cvtColor(check, cv2.COLOR_RGB2BGR))
    with open(os.path.join(OUT, "camera.json"), "w", encoding="utf-8") as stream:
        json.dump(seen, stream, indent=1)
    print("wrote tiago_rgb.png (%dx%d, %.0f%% robot), tiago_depth.npz, camera.json and check.png to %s"
          % (WIDTH, HEIGHT, 100 * drawn.mean(), os.path.relpath(OUT, os.path.dirname(os.path.dirname(OUT)))))
    return 0
