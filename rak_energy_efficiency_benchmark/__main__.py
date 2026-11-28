"""``python -m rak_energy_efficiency_benchmark COMMAND``::

    run    --controller rak|dls_ik|ccd_ik|mpc_nn_dynamics|pets [--dof 7 | 1-7] [--pairs P] [--threads T]   (defaults: machine.env)
           [--device cpu]
    status [--watch S]           one line per run: done / running / stopped / waiting

Every run resumes where it stopped and shows a progress bar. ``run_all.bash`` runs them all, one after another (the
power counter covers the whole CPU, so runs must not overlap). Fig. 6c-e: ``python -m robot_comparison figure``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
#: (controller, DoF): 6c is the RAK model on TIAGo 1-7 DoF; 6d and 6e every controller on TIAGo 7-DoF
RUNS = [("rak", n) for n in range(1, 8)] + [(c, 7) for c in ("dls_ik", "ccd_ik", "mpc_nn_dynamics", "pets")]
from .machine import config  # noqa: E402

MACHINE = config()                                     # machine.env: the defaults of run
PAIRS = int(MACHINE.get("PAIRS", 5))


def dofs(text: str) -> List[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(",")]


def status_text() -> str:
    from reaching_benchmark.progress import bar, clock
    lines = ["Energy benchmark, TIAGo (kinematic arm), %d reaches per run" % PAIRS, ""]
    for controller, n in RUNS:
        path = os.path.join(HERE, "results", "%s_tiago%d.json" % (controller, n))
        done, age = 0, None
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as stream:
                    done = len(json.load(stream).get("rows", []))
            except ValueError:
                pass
            age = time.time() - os.path.getmtime(path)
        if done >= PAIRS:
            state = "done"
        elif age is None:
            state = "waiting"
        elif age < 30 * 60:
            state = "running"
        else:
            state = "stopped"
        detail = "" if age is None or state == "done" else "last reach %s ago" % clock(age)
        lines.append("%-16s tiago%d %-8s %s %d/%d  %s" % (controller, n, state, bar(done / float(PAIRS), 12), done, PAIRS, detail))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rak_energy_efficiency_benchmark", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "status"))
    parser.add_argument("--controller", default="rak")
    parser.add_argument("--dof", default="7")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--threads", type=int, default=int(MACHINE.get("THREADS", 8)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--idle-s", type=float, default=float(MACHINE.get("IDLE_S", 10)))
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None)
    parser.add_argument("--any-resources", action="store_true",
                        help="run on a machine not set up as machine.env says (recorded in the result file)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "run":
        from .run import run
        for n in dofs(args.dof):
            print("wrote", run(args.controller, n, args.pairs, args.threads, args.device, args.idle_s, args.max_minutes, args.any_resources))
        return 0
    shown = 0
    while True:
        block = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + status_text()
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
