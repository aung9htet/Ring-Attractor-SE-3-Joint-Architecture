"""``python -m rak_tiago_inference COMMAND``::

    export --dof 1-7                       build the RAK model for tiago{n} and write configs/tiago{n}/{config.json, weights.npz}
    check  --dof 1-7                       the network rebuilt from those files alone against the original (same inputs)
    reach  --dof N [--plant gazebo|light] [--pairs 30] [--shard i/n] [--threads 8] [--max-minutes M]
    status [--plant gazebo|light] [--watch S]

``--dof`` takes a number, a range (1-7) or a list (2,4,7). ``--plant gazebo`` runs beside a TIAGo Gazebo started with
``docker/run.bash gazebo up NAME``. Reach runs resume where they stopped and show a progress bar. See README.md.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import List, Optional


def dofs(text: str) -> List[int]:
    out: List[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if not all(1 <= n <= 7 for n in out):
        raise SystemExit("TIAGo's arm has 1 to 7 joints")
    return out


def status_text(plant: str) -> str:
    from reaching_benchmark.progress import bar, clock

    RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")   # (run.py needs NumPy; status runs on the host)
    lines = ["Exported RAK network on TIAGo (%s), 30 targets per DoF" % plant, ""]
    for n in range(1, 8):
        paths = glob.glob(os.path.join(RESULTS, "tiago%d_%s*.json" % (n, plant)))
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
        lines.append("tiago%d  %-8s %s %2d/30  reached %2d  %s" % (n, state, bar(done / 30.0, 16), done, reached, detail))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rak_tiago_inference", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("export", "check", "reach", "status"))
    parser.add_argument("--dof", default="1-7")
    parser.add_argument("--plant", choices=("gazebo", "light"), default="gazebo")
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th pair from the i-th on")
    parser.add_argument("--threads", type=int, default=8, help="NEST threads (8, as exported)")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None, help="status: print again every this many seconds")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "export":
        from .export import export
        for n in dofs(args.dof):
            export(n)
    elif args.command == "check":
        from .check import check
        results = [check(n) for n in dofs(args.dof)]
        return 0 if all(results) else 1
    elif args.command == "reach":
        from .run import reach
        for n in dofs(args.dof):
            print("wrote", reach(n, args.plant, args.pairs, tuple(int(v) for v in args.shard.split("/")), args.threads, args.max_minutes))
    else:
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
