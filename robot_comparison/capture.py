"""The set-up pictures of Fig. 6a for the robots in Gazebo (TIAGo, Franka Research 3, UR5e), one routine for all.

The arm is moved to the start of its test pair 0, in lock step. A camera like the TIAGo world's (640 x 480, 0.9 rad
field of view, ``libgazebo_ros_camera``) is added, aimed at the middle of the robot: its arm in that pose, and its base
down to the floor. It stands at ``azimuth`` (rad, measured from the robot's own forward direction, its base link's x
axis in the world; positive to the robot's left) and ``elevation`` (rad above the horizontal), as far away as fits the
robot with ``margin``. One frame is saved to ``robot_comparison/setups/<name>.png``. With ``candidates``, a frame per
azimuth goes to ``robot_comparison/setups/candidates/`` instead, to choose the view from. Needs a Gazebo that renders
cameras (started with ``--gpu``). Pictures, not results.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOV = 0.9
CAMERA_SDF = """<?xml version="1.0"?>
<sdf version="1.4"><model name="setup_camera"><static>true</static><link name="link">
  <sensor type="camera" name="setup_camera"><camera><horizontal_fov>%g</horizontal_fov>
    <image><width>640</width><height>480</height><format>R8G8B8</format></image><clip><near>0.05</near><far>50</far></clip>
  </camera>
  <plugin name="camera_plugin" filename="libgazebo_ros_camera.so"><alwaysOn>true</alwaysOn><updateRate>10</updateRate>
    <cameraName>setup_camera</cameraName><imageTopicName>image_raw</imageTopicName><cameraInfoTopicName>camera_info</cameraInfoTopicName>
    <frameName>setup_camera_frame</frameName></plugin>
  </sensor></link></model></sdf>""" % FOV


def quaternion(roll: float, pitch: float, yaw: float):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(yaw / 2), math.sin(yaw / 2))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def rotation(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frame(image_message: Any) -> np.ndarray:
    import cv2
    m = image_message
    image = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else image


def gazebo_picture(name: str, chain: Any, link: Any, robot: Any, base_link: str, azimuth: float = -0.6, elevation: float = 0.25,
                   margin: float = 1.2, candidates: Optional[Sequence[float]] = None) -> None:
    import cv2
    import rospy
    from gazebo_msgs.msg import ModelState
    from gazebo_msgs.srv import GetLinkState, SetModelState, SpawnModel
    from geometry_msgs.msg import Point, Pose, Quaternion
    from sensor_msgs.msg import Image

    from reaching_benchmark.benchmark import test_pairs

    start = test_pairs(chain, 1)[0].start
    try:
        robot.reset(start)                                             # the start of test pair 0, in lock step
        rospy.wait_for_service("/gazebo/get_link_state", timeout=30)
        state = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)(link_name=base_link, reference_frame="world").link_state
        p, o = state.pose.position, state.pose.orientation
        origin, turn = np.array([p.x, p.y, p.z]), rotation((o.x, o.y, o.z, o.w))
        points = [origin + turn @ np.asarray(xyz) for xyz, _ in chain.frames(start)]
        points += [origin, np.array([origin[0], origin[1], 0.0])]   # the base, down to the floor
        points = np.array(points)
        low, high = points.min(axis=0), points.max(axis=0)
        middle, size = (low + high) / 2.0, float(np.linalg.norm(high - low))
        distance = margin * (size / 2.0) / math.tan(0.75 * FOV / 2.0)     # the vertical field (3:4) is the narrower
        heading = math.atan2(turn[1, 0], turn[0, 0])                  # the robot's forward direction in the world

        def pose(a: float) -> Pose:
            d = np.array([math.cos(elevation) * math.cos(heading + a), math.cos(elevation) * math.sin(heading + a), math.sin(elevation)])
            eye = middle + distance * d
            yaw, pitch = math.atan2(-d[1], -d[0]), math.atan2(d[2], math.hypot(d[0], d[1]))   # look back at the middle
            return Pose(position=Point(*eye), orientation=Quaternion(*quaternion(0.0, pitch, yaw)))

        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=30)
        rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(model_name="setup_camera", model_xml=CAMERA_SDF,
                                                                  robot_namespace="", initial_pose=pose(azimuth), reference_frame="world")
    finally:
        (link.close if hasattr(link, "close") else link._unpause)()   # physics runs: the camera renders
    move = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
    views = [(a, os.path.join(HERE, "setups", "candidates", "%s_az%+04d.png" % (name, round(math.degrees(a)))))
             for a in candidates] if candidates else [(azimuth, os.path.join(HERE, "setups", name + ".png"))]
    os.makedirs(os.path.dirname(views[0][1]), exist_ok=True)
    for a, out in views:
        move(ModelState(model_name="setup_camera", pose=pose(a), reference_frame="world"))
        time.sleep(0.5)
        for _ in range(100):           # frames from before the move, or before the scene is drawn, are skipped
            image = frame(rospy.wait_for_message("/setup_camera/image_raw", Image, timeout=60))
            if image.std() > 5.0 and _ >= 3:
                break
        cv2.imwrite(out, image)
        print("picture written to", out, flush=True)
