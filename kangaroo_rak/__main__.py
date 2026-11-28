"""``python -m kangaroo_rak COMMAND``::

    reach  --arm left|right [--plant mujoco|light] [--pairs 30] [--shard i/n] [--threads 8] [--max-minutes M]
    status [--plant mujoco|light] [--watch S]      one line per run: done / running / stopped / waiting

``--plant mujoco`` runs beside a Kangaroo started with ``kangaroo_rak/docker/run.bash up NAME``; ``light`` is the
kinematic plant (no simulator). Every reach run resumes where it stopped and shows a progress bar. Fig. 6:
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

    ARMS = ("left", "right")                            # (run.py needs NumPy; status runs on the host)
    RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    now, lines = time.time(), ["RAK model on Kangaroo (%s), 30 targets per arm" % plant, ""]
    for controller in ("rak",):
        for arm in ARMS:
            paths = glob.glob(os.path.join(RESULTS, "%s_%s*.json" % (plant, arm)))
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
                a = now - os.path.getmtime(path)
                age = a if age is None else min(age, a)
            if done >= 30:
                state, detail = "done", "took %s" % clock(wall)
            elif not paths:
                state, detail = "waiting", "not started"
            elif age is not None and age < 20 * 60:
                state, detail = "running", "%s left, last trial %s ago" % (clock(left), clock(age))
            else:
                state, detail = "stopped", "last trial %s ago: run again to resume" % clock(age)
            lines.append("%-4s %-6s %-8s %s %2d/30  reached %2d  %s" % (controller.upper(), arm, state, bar(done / 30.0, 16), done,
                                                                        reached, detail))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kangaroo_rak", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("reach", "status"))
    parser.add_argument("--arm", choices=("left", "right"))
    parser.add_argument("--plant", choices=("mujoco", "light"), default="mujoco")
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th pair from the i-th on")
    parser.add_argument("--threads", type=int, default=8, help="NEST threads (RAK model)")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None, help="status: print again every this many seconds")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "reach":
        if not args.arm:
            parser.error("reach needs --arm")
        from .run import reach
        print("wrote", reach(args.arm, args.plant, args.pairs, tuple(int(v) for v in args.shard.split("/")),
                             args.threads, args.max_minutes))
    elif args.command == "status":
        shown = 0
        while True:
            block = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + status_text(args.plant)
            if args.watch and sys.stdout.isatty() and shown:
                sys.stdout.write("\033[%dF\033[J" % shown)
            print(block, flush=True)
            shown = block.count("\n") + 1
            if not args.watch:
                break
            try:
                time.sleep(args.watch)
            except KeyboardInterrupt:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
