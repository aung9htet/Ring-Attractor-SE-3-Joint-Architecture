"""``python -m experiments.robots COMMAND --robot ROBOT`` (Fig. 6a, b; README.md; ``run.bash ROBOT`` does a whole robot)::

    reach   --robot R [--arm A] [--plant gazebo|mujoco|light] [--pairs 30] [--shard i/n] [--threads 8] [--max-minutes M]
    status  [--robot R] [--watch S]      one line per run: done / running / stopped / waiting, reached, time left
    capture --robot R                    the set-up picture of Fig. 6a: robots/<robot>/setup.png (tiago too)
    pairs   --robot ur5e                 check the UR5e's candidate pairs in Gazebo: robots/ur5e/pairs.json

Robots: experiment.yaml (franka_fr3, ur5e, kangaroo). ``reach`` runs beside the robot's simulator
(``robots/<robot>/docker/run.bash exec NAME -- '...'``) or anywhere with ``--plant light``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import List, Optional

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def status_text(only: Optional[str] = None) -> str:
    """Standard library and PyYAML only: runs on the host."""

    from benchmark.progress import bar, clock
    with open(os.path.join(HERE, "experiment.yaml"), encoding="utf-8") as stream:
        plan = yaml.safe_load(stream)
    total, lines = int(plan["pairs"]), []
    for robot, spec in plan["robots"].items():
        if only and robot != only:
            continue
        for arm in spec["arms"]:
            stem = spec["plant"] + ("_" + arm if len(spec["arms"]) > 1 else "")
            paths = glob.glob(os.path.join(REPO, spec["results"], stem + "*.json"))
            done = reached = 0
            wall = left = 0.0
            age = None
            for path in paths:
                try:
                    with open(path, encoding="utf-8") as stream:
                        document = json.load(stream)
                except (OSError, ValueError):
                    continue
                rows = document.get("rows", [])
                done += len(rows)
                reached += sum(bool(r.get("reached")) for r in rows)
                wall = max(wall, float(document.get("wall_s") or 0.0))
                if rows:
                    left = max(left, float(document["wall_s"]) / len(rows) * (int(document["planned"]) - len(rows)))
                a = time.time() - os.path.getmtime(path)
                age = a if age is None else min(age, a)
            if done >= total:
                state, detail = "done", "took %s" % clock(wall)
            elif not paths:
                state, detail = "waiting", "not started"
            elif age is not None and age < 20 * 60:
                state, detail = "running", "%s left, last reach %s ago" % (clock(left), clock(age))
            else:
                state, detail = "stopped", "last reach %s ago: run again to resume" % clock(age)
            lines.append("%-12s %-16s %-8s %s %2d/%d  reached %2d  %s" % (robot, stem, state, bar(done / float(total), 16),
                                                                       done, total, reached, detail))
    return "RAK model on the robots of Fig. 6, %d targets each\n\n" % total + "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.robots", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("reach", "status", "capture", "pairs"))
    parser.add_argument("--robot")
    parser.add_argument("--arm")
    parser.add_argument("--plant")
    parser.add_argument("--pairs", type=int, default=None)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th pair from the i-th on")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None, help="status: print again every this many seconds")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "reach":
        from .run import reach
        i, n = (int(v) for v in args.shard.split("/"))
        print("wrote", reach(args.robot, args.arm, args.plant, args.pairs, (i, n), args.threads, args.max_minutes))
        return 0
    if args.command == "capture":
        from .capture import picture
        picture(args.robot)
        return 0
    if args.command == "pairs":
        if args.robot != "ur5e":
            parser.error("pairs: only the UR5e has checked pairs")
        from robots.ur5e.pairs import check
        print("wrote", check())
        return 0
    shown = 0
    while True:
        block = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + status_text(args.robot)
        if args.watch and sys.stdout.isatty() and shown:
            sys.stdout.write("\033[%dF\033[J" % shown)
        print(block, flush=True)
        shown = block.count("\n") + 1
        if not args.watch:
            return 0
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
