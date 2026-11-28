"""The UR5e's 30 test pairs: the arm's pose pairs from the test seed, kept only where Gazebo can place the arm.

Some pose pairs drawn within the joint limits cannot be taken by the UR5e in Gazebo: the arm stops on the way, 2 to
3 rad short of the start. A reach from there starts from the wrong pose. So the pairs are drawn as for every arm
(``reaching_benchmark.targets.pose_pairs``, the test seed), in order, and each candidate is checked once in Gazebo:
the arm is placed at its start and then at its goal pose, as a reach does (``GazeboRobot.reset``, from wherever the
arm is). A candidate is kept when both placements end within ``KEEP_RAD`` of every joint; the first 30 kept are the
test pairs, numbered 0 to 29. The check is written to ``pairs.json`` (kept and rejected candidates, the joint
offsets), which every reach reads.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import numpy as np

from reaching_benchmark.geometry.rotations import wrap
from reaching_benchmark.progress import Progress, say
from reaching_benchmark.targets import TEST_SEED, PosePair, pose_pairs

from . import chains as _chains  # noqa: F401  (registers the arm)

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pairs.json")
KEEP_RAD = 0.05
CANDIDATES = 120


def offset(robot: Any, q: np.ndarray) -> np.ndarray:
    return np.abs(wrap(robot.q - robot.chain.clip(q)))


def check(count: int = 30, candidates: int = CANDIDATES) -> str:
    """Place the arm at each candidate in Gazebo (beside ``ur5e_rak/docker/run.bash up NAME``); writes ``pairs.json``."""

    from reaching_benchmark.geometry.chains import get_chain
    from .link import ArmLink
    from .robot import ArmRobot

    chain = get_chain(_chains.CHAIN_NAME)
    robot = ArmRobot(chain, ArmLink())
    kept: List[int] = []
    checked: List[Dict[str, Any]] = []
    progress = Progress("ur5e pairs", count, unit="pair")
    try:
        for pair in pose_pairs(chain, candidates, TEST_SEED):
            if len(kept) >= count:
                break
            progress.start("candidate %d" % pair.index)
            robot.reset(pair.start)
            start_off = offset(robot, pair.start)
            robot.reset(pair.goal_pose)
            goal_off = offset(robot, pair.goal_pose)
            ok = float(start_off.max()) < KEEP_RAD and float(goal_off.max()) < KEEP_RAD
            checked.append({"candidate": pair.index, "kept": ok, "start_off_rad": start_off.tolist(), "goal_off_rad": goal_off.tolist()})
            if ok:
                kept.append(pair.index)
                progress.finish(True, "candidate %d kept (%d of %d)" % (pair.index, len(kept), count))
            else:
                say("candidate %d dropped: start %.2f rad off (joint %d), goal %.2f rad off (joint %d)" % (
                    pair.index, start_off.max(), int(start_off.argmax()) + 1, goal_off.max(), int(goal_off.argmax()) + 1))
        progress.close()
    finally:
        robot.link.close()
    if len(kept) < count:
        raise RuntimeError("only %d of %d candidates could be placed" % (len(kept), candidates))
    with open(PATH, "w", encoding="utf-8") as stream:
        json.dump({"seed": TEST_SEED, "keep_rad": KEEP_RAD, "kept": kept, "checked": checked}, stream, indent=1)
    return PATH


def test_pairs(chain: Any, count: int = 30) -> List[PosePair]:
    """The kept candidates, in order, numbered 0.. (``candidate`` = the index among all drawn pairs)."""

    with open(PATH, encoding="utf-8") as stream:
        kept = json.load(stream)["kept"]
    drawn = pose_pairs(chain, max(kept) + 1, TEST_SEED)
    return [PosePair(i, drawn[c].start, drawn[c].goal_pose, drawn[c].goal, drawn[c].goal_position) for i, c in enumerate(kept[:count])]


def candidate(index: int) -> int:
    with open(PATH, encoding="utf-8") as stream:
        return int(json.load(stream)["kept"][index])
