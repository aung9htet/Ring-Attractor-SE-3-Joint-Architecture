"""``python -m ur5e_rak capture``: the set-up picture of Fig. 6a, from a camera added to the running
Gazebo (started with ``ur5e_rak/docker/run.bash up NAME --gpu``), by ``robot_comparison.capture.gazebo_picture``: the arm
at the start of test pair 0, seen from AZIMUTH (from the robot's forward direction) and ELEVATION, the whole robot in
the frame. A picture, not a result.
"""

from __future__ import annotations

import math

#: the view (rad): azimuth from the robot's forward direction (positive: its left), elevation
AZIMUTH, ELEVATION, MARGIN = math.radians(30), math.radians(12), 1.2   # as Kangaroo's picture: 30 deg to its left, 12 deg above


def main() -> None:
    from reaching_benchmark.geometry.chains import get_chain
    from robot_comparison.capture import gazebo_picture

    from .chains import CHAIN_NAME
    from .link import ArmLink
    from .robot import ArmRobot

    chain = get_chain(CHAIN_NAME)
    link = ArmLink()
    gazebo_picture("ur5e", chain, link, ArmRobot(chain, link), "robot::base_link", AZIMUTH, ELEVATION, MARGIN)


if __name__ == "__main__":
    main()
