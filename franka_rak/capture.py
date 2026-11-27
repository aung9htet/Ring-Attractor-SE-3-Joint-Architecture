"""``python -m franka_rak capture [--candidates]``: the set-up picture of Fig. 6a, from a camera added to the running
Gazebo (started with ``franka_rak/docker/run.bash up NAME --gpu``), by ``robot_comparison.capture.gazebo_picture``: the arm
at the start of test pair 0, seen from AZIMUTH (from the robot's forward direction) and ELEVATION, the whole robot in
the frame. ``--candidates`` writes a frame every 45 deg around the robot to choose the view from. A picture, not a result.
"""

from __future__ import annotations

import math

#: the view chosen from the candidates (rad): azimuth from the robot's forward direction (positive: its left), elevation
AZIMUTH, ELEVATION, MARGIN = math.radians(45), 0.25, 1.2     # front-left: the arm and every joint, from the front


def main(candidates: bool = False) -> None:
    from reaching_benchmark.geometry.chains import get_chain
    from robot_comparison.capture import gazebo_picture

    from .chains import CHAIN_NAME
    from .link import ArmLink
    from .robot import ArmRobot

    chain = get_chain(CHAIN_NAME)
    link = ArmLink()
    gazebo_picture("franka", chain, link, ArmRobot(chain, link), "fr3::fr3_link0", AZIMUTH, ELEVATION, MARGIN,
                   [math.radians(a) for a in range(-180, 180, 45)] if candidates else None)


if __name__ == "__main__":
    main()
