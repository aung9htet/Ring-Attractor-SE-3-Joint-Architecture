"""``python -m robot_comparison figure``: Fig. 6 -> robot_comparison/figures/ (from the robots' result files).

``python -m robot_comparison capture-tiago``: TIAGo's set-up picture, beside a TIAGo Gazebo started with
``docker/run.bash gazebo up NAME --gpu`` (see capture.py; Franka and UR5e: ``python -m franka_rak capture`` etc.).
"""

import math
import sys

#: TIAGo's view (rad): azimuth from its forward direction (positive: its left), elevation
TIAGO_VIEW = (math.radians(60), math.radians(12), 1.15)   # as Kangaroo's picture, from the front: torso_lift_link's x points
#                                                          # to TIAGo's right side, so its front is at 90 deg; 30 deg from it toward the arm

if __name__ == "__main__":
    args = sys.argv[1:]
    if args in (["figure"], ["figure", "--preview-improved"]):
        from .figure import main
        main(preview=len(args) == 2)
    elif args == ["capture-tiago"]:
        from reaching_benchmark.geometry.chains import get_chain
        from reaching_benchmark.plants.gazebo_robot import GazeboRobot, RosLink

        from .capture import gazebo_picture
        chain = get_chain("tiago7")
        link = RosLink(camera_topic=None)
        gazebo_picture("tiago", chain, link, GazeboRobot(chain, link), "tiago::torso_lift_link", *TIAGO_VIEW)
    else:
        raise SystemExit("usage: python -m robot_comparison figure [--preview-improved] | capture-tiago")
