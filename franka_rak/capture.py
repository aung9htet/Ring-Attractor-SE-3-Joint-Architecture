"""``python -m franka_rak capture``: the set-up picture of Fig. 6a, from a camera in the running Gazebo.

The arm is moved to the start of test pair 0 (as in the TIAGo picture of the paper), a camera like the TIAGo world's
(640 x 480, 0.9 rad field of view, ``libgazebo_ros_camera``) is added in front of the robot and to its right, looking
at the arm, and one frame is saved to ``robot_comparison/setups/<robot>.png``. Needs a Gazebo started with
``docker/run.bash up NAME --gpu`` (the camera renders through the desktop's GPU). A picture, not a result.
"""

from __future__ import annotations

import math
import os

import numpy as np

ROBOT = "franka"
EYE = (1.45, -1.05, 0.95)        # camera position (m), robot base at the origin
LOOK_AT = (0.0, 0.0, 0.45)
CAMERA_SDF = """<?xml version="1.0"?>
<sdf version="1.4"><model name="setup_camera"><static>true</static><link name="link">
  <sensor type="camera" name="setup_camera"><camera><horizontal_fov>0.9</horizontal_fov>
    <image><width>640</width><height>480</height><format>R8G8B8</format></image><clip><near>0.05</near><far>50</far></clip>
  </camera>
  <plugin name="camera_plugin" filename="libgazebo_ros_camera.so"><alwaysOn>true</alwaysOn><updateRate>10</updateRate>
    <cameraName>setup_camera</cameraName><imageTopicName>image_raw</imageTopicName><cameraInfoTopicName>camera_info</cameraInfoTopicName>
    <frameName>setup_camera_frame</frameName></plugin>
  </sensor></link></model></sdf>"""


def quaternion(roll: float, pitch: float, yaw: float):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(yaw / 2), math.sin(yaw / 2))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def main() -> str:
    import cv2
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Point, Pose, Quaternion
    from sensor_msgs.msg import Image

    from reaching_benchmark.benchmark import test_pairs
    from reaching_benchmark.geometry.chains import get_chain

    from .chains import CHAIN_NAME
    from .link import ArmLink
    from .robot import ArmRobot

    chain = get_chain(CHAIN_NAME)
    link = ArmLink()
    try:
        ArmRobot(chain, link).reset(test_pairs(chain, 1)[0].start)          # the start of test pair 0, in lock step
        dx, dy, dz = (LOOK_AT[k] - EYE[k] for k in range(3))
        yaw, pitch = math.atan2(dy, dx), math.atan2(-dz, math.hypot(dx, dy))  # positive pitch looks down
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=30)
        rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(
            model_name="setup_camera", model_xml=CAMERA_SDF, robot_namespace="",
            initial_pose=Pose(position=Point(*EYE), orientation=Quaternion(*quaternion(0.0, pitch, yaw))), reference_frame="world")
    finally:
        link.close()                                                         # physics runs: the camera renders
    for _ in range(100):                     # the first frames can come before the scene is drawn (one flat colour)
        frame = rospy.wait_for_message("/setup_camera/image_raw", Image, timeout=60)
        image = np.frombuffer(frame.data, np.uint8).reshape(frame.height, frame.step)[:, :frame.width * 3].reshape(frame.height, frame.width, 3)
        if image.std() > 5.0:
            break
    else:
        raise RuntimeError("the camera shows one flat colour: is the robot in view, and Gazebo started with --gpu?")
    if frame.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot_comparison", "setups", ROBOT + ".png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, image)
    print("set-up picture written to", out)
    return out


if __name__ == "__main__":
    main()
