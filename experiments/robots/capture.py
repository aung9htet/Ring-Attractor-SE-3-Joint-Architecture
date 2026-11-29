"""The set-up pictures of Fig. 6a for the robots in Gazebo (TIAGo, Franka Research 3, UR5e), one routine for all.

The arm is moved to the start of its test pair 0, in lock step. A camera like the TIAGo world's (640 x 480, 0.9 rad
field of view, ``libgazebo_ros_camera``) is added, aimed at the middle of the robot: its arm in that pose, and its base
down to the floor. It stands at ``azimuth`` (rad, measured from the robot's own forward direction, its base link's x
axis in the world; positive to the robot's left) and ``elevation`` (rad above the horizontal), as far away as fits the
robot with ``margin``. One frame is saved to ``robots/<name>/setup.png``. Needs a Gazebo that renders
cameras (started with ``--gpu``). Pictures, not results.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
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
                   margin: float = 1.2) -> None:
    import cv2
    import rospy
    from gazebo_msgs.srv import GetLinkState, SpawnModel
    from geometry_msgs.msg import Point, Pose, Quaternion
    from sensor_msgs.msg import Image

    from benchmark.runner import test_pairs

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
    for count in range(100):              # frames from before the scene is drawn (one flat colour) are skipped
        image = frame(rospy.wait_for_message("/setup_camera/image_raw", Image, timeout=60))
        if image.std() > 5.0 and count >= 3:
            break
    out = os.path.join(REPO, "robots", name, "setup.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, image)
    print("picture written to", out, flush=True)


# ---- Kangaroo (MuJoCo, rendered off-screen) ----------------------------------------------------------------------
SCENE = ("/opt/ros/humble/share/kangaroo_mujoco/models/mjcf_data_floating_4dof_no-end-effector_no-end-effector_fixed/"
         "scene_empty.xml")
WIDTH, HEIGHT = 640, 480


def kangaroo_picture() -> str:
    """Kangaroo: drawn by MuJoCo itself (no simulation runs), the left arm at the start of test pair 0."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    from benchmark.runner import test_pairs
    from benchmark.geometry.chains import get_chain

    import robots
    robots.register()

    spec = mujoco.MjSpec.from_file(SCENE)
    # PAL's IMU and sole links carry only geoms of zero mass, which this MuJoCo version refuses to compile (the
    # simulation's newer one accepts them): 0.1 g each lets it compile; the picture is only drawn, nothing is simulated
    for body in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY):
        if body.mass == 0 and not body.explicitinertial:
            for geom in body.geoms:
                geom.mass = 1e-4
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
    chain = get_chain("kangaroo_left_4_dof")
    for joint, angle in zip(chain.joints, test_pairs(chain, 1)[0].start):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint.name)]] = angle
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    torso = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")]
    camera.lookat[:] = torso + [0.0, 0.1, 0.05]
    camera.distance, camera.azimuth, camera.elevation = 3.0, 210.0, -12.0
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.update_scene(data, camera)
    image = renderer.render()
    out = os.path.join(REPO, "robots", "kangaroo", "setup.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.imsave(out, image)
    print("set-up picture written to", out)
    return out


def picture(robot: str) -> None:
    """The set-up picture of Fig. 6a: ``robots/<robot>/setup.png`` (beside the robot's simulator with a renderer:
    ``robots/<robot>/docker/run.bash up NAME --gpu``; TIAGo: ``docker/run.bash gazebo up NAME --gpu``; Kangaroo: in its
    image, nothing running)."""

    import robots
    from benchmark.geometry.chains import get_chain
    robots.register()
    if robot == "kangaroo":
        kangaroo_picture()
        return
    if robot == "tiago":
        from benchmark.plants.gazebo_robot import GazeboRobot, RosLink
        chain = get_chain("tiago_7_dof")
        link = RosLink(camera_topic=None)
        gazebo_picture("tiago", chain, link, GazeboRobot(chain, link), "tiago::torso_lift_link", *TIAGO_VIEW)
        return
    from benchmark.plants.gazebo_arm import ArmLink, ArmRobot
    from .run import spec
    view = spec(robot)["picture"]
    described = robots.robots()[robot]
    arm = next(iter(described["arms"].values()))
    chain = get_chain("%s_%d_dof" % (next(iter(described["arms"])), len(arm["joints"])))
    link = ArmLink([j["name"] for j in arm["joints"]], described["command_topic"])
    gazebo_picture(robot, chain, link, ArmRobot(chain, link), view["link"], math.radians(view["azimuth_deg"]),
                   math.radians(view["elevation_deg"]), view["margin"])


#: TIAGo's view (rad): azimuth from its forward direction (positive: its left), elevation, margin; from its front
#: (torso_lift_link's x points to its right side, so its front is at 90 deg), 30 deg from it toward the arm
TIAGO_VIEW = (math.radians(60), math.radians(12), 1.15)
