"""``python -m ur5e_rak COMMAND``::

    reach  [--plant gazebo|light] [--pairs 30] [--shard i/n] [--threads 8] [--max-minutes M]
    status [--plant gazebo|light] [--watch S]      one line per run: done / running / stopped / waiting
    pairs                                          check the candidate pairs in Gazebo -> pairs.json (before reach)
    capture                                        the set-up picture of Fig. 6a (beside a Gazebo started with up NAME --gpu)

``--plant gazebo`` runs beside a Gazebo started with ``ur5e_rak/docker/run.bash up NAME``; ``light`` is the
kinematic plant (no simulator). A reach run resumes where it stopped and shows a progress bar. Fig. 6:
``python -m robot_comparison figure``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import List, Optional


def status_text(plant: str) -> str:
    from reaching_benchmark.progress import bar, clock

    CHAIN_NAME = "ur5e"                                   # (chains.py needs NumPy; status runs on the host)
    RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    paths = glob.glob(os.path.join(RESULTS, plant + "*.json"))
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
    if done >= 30:
        state, detail = "done", "took %s" % clock(wall)
    elif not paths:
        state, detail = "waiting", "not started"
    elif age is not None and age < 20 * 60:
        state, detail = "running", "%s left, last trial %s ago" % (clock(left), clock(age))
    else:
        state, detail = "stopped", "last trial %s ago: run again to resume" % clock(age)
    return "RAK model on %s (%s), 30 targets\n\n%-8s %s %2d/30  reached %2d  %s" % (CHAIN_NAME, plant, state, bar(done / 30.0, 16),
                                                                                done, reached, detail)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m " + __package__, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("reach", "status", "capture", "pairs"))
    parser.add_argument("--plant", choices=("gazebo", "light"), default="gazebo")
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th pair from the i-th on")
    parser.add_argument("--threads", type=int, default=8, help="NEST threads (8, as the TIAGo runs)")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None, help="status: print again every this many seconds")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "capture":
        from .capture import main as capture
        capture()
        return 0
    if args.command == "pairs":
        from .pairs import check
        print("wrote", check(args.pairs))
        return 0
    if args.command == "reach":
        from .run import reach
        print("wrote", reach(args.plant, args.pairs, tuple(int(v) for v in args.shard.split("/")), args.threads, args.max_minutes))
        return 0
    shown = 0
    while True:
        block = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + status_text(args.plant)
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
