"""The reach ball around the rendered TIAGo (NumPy only): which pixel sees which cell of the ball, in front of or
behind the robot, and where a 3-D point lands in the picture.

The camera is the one MuJoCo drew with (``camera.json``: eye, forward, up, vertical field of view, size; a pinhole).
Depth is along the view (MuJoCo's depth picture), so a point of the ball is hidden where the robot's depth is smaller.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.path.join(HERE, "robots", "tiago", "workspace")


def project(points: np.ndarray, camera: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel (x right, y down; pixel centres at +0.5) and depth along the view of world points (m, 3)."""

    eye, forward, up = (np.array(camera[k], dtype=float) for k in ("eye", "forward", "up"))
    right = np.cross(forward, up)
    focal = (camera["size"][1] / 2.0) / math.tan(math.radians(camera["fovy_deg"]) / 2.0)
    seen = np.atleast_2d(np.asarray(points, dtype=float)) - eye
    depth = seen @ forward
    pixel = np.stack([camera["size"][0] / 2.0 + focal * (seen @ right) / depth,
                      camera["size"][1] / 2.0 - focal * (seen @ up) / depth], axis=1)
    return pixel, depth


def load(read_json=None) -> Dict[str, Any]:
    """The render (RGBA, 0-1), its depth, the camera and the scene; ``read_json``: how to read the JSON files (the
    figure passes ``analysis.common.read`` so their hashes are kept)."""

    import matplotlib.image

    reader = read_json or (lambda path: json.load(open(path, encoding="utf-8")))
    with np.load(os.path.join(FOLDER, "tiago_depth.npz")) as stored:
        depth = stored["depth"].astype(float)
    return {"rgba": matplotlib.image.imread(os.path.join(FOLDER, "tiago_rgb.png")), "depth": depth,
            "camera": reader(os.path.join(FOLDER, "camera.json")), "scene": reader(os.path.join(FOLDER, "scene.json"))}


def ball_hits(camera: Dict[str, Any], centre: np.ndarray, radius: float) -> Dict[str, np.ndarray]:
    """For every pixel, where its ray meets the ball: front and back points (world) and their depths along the view;
    ``hit`` is False where the ray misses."""

    width, height = camera["size"]
    eye, forward, up = (np.array(camera[k], dtype=float) for k in ("eye", "forward", "up"))
    right = np.cross(forward, up)
    focal = (height / 2.0) / math.tan(math.radians(camera["fovy_deg"]) / 2.0)
    x, y = np.meshgrid((np.arange(width) + 0.5 - width / 2.0) / focal, (np.arange(height) + 0.5 - height / 2.0) / focal)
    ray = forward[None, None, :] + x[..., None] * right - y[..., None] * up
    ray /= np.linalg.norm(ray, axis=2, keepdims=True)
    offset = eye - np.asarray(centre, dtype=float)
    b = ray @ offset
    c = offset @ offset - radius * radius
    disc = b * b - c
    hit = disc > 0
    root = np.sqrt(np.where(hit, disc, 0.0))
    near, far = -b - root, -b + root
    along = ray @ forward
    return {"hit": hit, "front": eye + near[..., None] * ray, "back": eye + far[..., None] * ray,
            "front_depth": near * along, "back_depth": far * along}


def nearest(points: np.ndarray, centre: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The cell (index of the nearest direction) of points around ``centre``; same shape as ``points[..., 0]``."""

    flat = (np.asarray(points, dtype=float) - centre).reshape(-1, 3)
    out = np.empty(flat.shape[0], dtype=int)
    for first in range(0, flat.shape[0], 400_000):
        chunk = flat[first:first + 400_000]
        out[first:first + 400_000] = np.argmax(chunk @ directions.T, axis=1)
    return out.reshape(np.asarray(points).shape[:-1])


def stripes(shape: Tuple[int, int], period: int = 14) -> np.ndarray:
    """A diagonal hatch, True on the dark stripes."""

    y, x = np.indices(shape)
    return ((x + y) % period) < period // 3


def composite(render: Dict[str, Any], centre_world: np.ndarray, radius: float, directions: np.ndarray,
              cell_rgba: np.ndarray, hatch: np.ndarray, back_alpha: float, front_alpha: float, over_robot: float,
              stripe: Tuple[float, float, float, float] = (0.78, 0.80, 0.81, 1.0)) -> np.ndarray:
    """The picture with the ball's cells painted in: back surface, then the robot, then the front surface (see-through).
    ``cell_rgba`` (cells, 4): each cell's colour; ``hatch`` (cells,): cells drawn hatched in ``stripe``.
    Returns RGBA (0-1), transparent where neither the robot nor the ball is."""

    camera, depth, rgba = render["camera"], render["depth"], render["rgba"]
    hits = ball_hits(camera, centre_world, radius)
    robot = depth > 0
    out = np.zeros(depth.shape + (4,))
    out[..., :3] = 1.0
    lines = stripes(depth.shape)

    def paint(side: str, alpha_free: float, alpha_on_robot: float) -> None:
        cell = nearest(hits[side], centre_world, directions)
        colour = cell_rgba[cell]
        colour = np.where((hatch[cell] & lines)[..., None], np.array(stripe), colour)
        shown = hits["hit"] & (~robot | (hits[side + "_depth"] < depth))
        alpha = np.where(robot, alpha_on_robot, alpha_free) * shown
        out[..., :3] = out[..., :3] * (1 - alpha[..., None]) + colour[..., :3] * alpha[..., None]
        out[..., 3] = np.maximum(out[..., 3], np.where(shown, np.maximum(alpha, out[..., 3]), out[..., 3]))

    paint("back", back_alpha, 0.0)
    robot_alpha = rgba[..., 3] if rgba.shape[2] == 4 else robot.astype(float)
    out[..., :3] = out[..., :3] * (1 - robot_alpha[..., None]) + rgba[..., :3] * robot_alpha[..., None]
    out[..., 3] = np.maximum(out[..., 3], robot_alpha)
    paint("front", front_alpha, front_alpha * over_robot)
    out[..., 3] = np.where(hits["hit"] | robot, 1.0, 0.0)
    return out


def visibility(points: np.ndarray, render: Dict[str, Any], centre_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels of world points, and how each is seen: 2 on the near side of the ball and not behind the robot, 1 on the
    far side and not behind the robot, 0 behind the robot."""

    pixel, along = project(points, render["camera"])
    depth = render["depth"]
    h, w = depth.shape
    col = np.clip(np.floor(pixel[:, 0]).astype(int), 0, w - 1)
    row = np.clip(np.floor(pixel[:, 1]).astype(int), 0, h - 1)
    robot = depth[row, col]
    hidden = (robot > 0) & (robot < along - 0.005)
    eye = np.array(render["camera"]["eye"], dtype=float)
    near_side = np.linalg.norm(np.atleast_2d(points) - eye, axis=1) <= np.linalg.norm(centre_world - eye)
    return pixel, np.where(hidden, 0, np.where(near_side, 2, 1))


def grid_lines(centre_world: np.ndarray, radius: float, azimuth_step: float = 30.0, elevation_step: float = 30.0,
               points: int = 181) -> List[np.ndarray]:
    """The ball's wireframe: meridians every ``azimuth_step`` degrees and parallels every ``elevation_step``, as 3-D
    polylines (world)."""

    lines = []
    t = np.radians(np.linspace(-90, 90, points))
    for az in np.radians(np.arange(-180, 180, azimuth_step)):
        lines.append(centre_world + radius * np.stack([np.cos(t) * np.cos(az), np.cos(t) * np.sin(az), np.sin(t)], axis=1))
    s = np.radians(np.linspace(-180, 180, 2 * points))
    for el in np.radians(np.arange(-90 + elevation_step, 90, elevation_step)):
        lines.append(centre_world + radius * np.stack([np.cos(el) * np.cos(s), np.cos(el) * np.sin(s), np.full_like(s, np.sin(el))], axis=1))
    return lines


def outline(camera: Dict[str, Any], centre_world: np.ndarray, radius: float, points: int = 721) -> np.ndarray:
    """The ball's silhouette in the picture (pixels)."""

    eye = np.array(camera["eye"], dtype=float)
    towards = centre_world - eye
    distance = np.linalg.norm(towards)
    towards /= distance
    a = np.cross(towards, [0.0, 0.0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(towards, a)
    rim_radius = radius * math.sqrt(1 - (radius / distance) ** 2)
    rim_centre = centre_world - towards * radius * radius / distance
    t = np.linspace(0, 2 * np.pi, points)
    rim = rim_centre + rim_radius * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    return project(rim, camera)[0]
