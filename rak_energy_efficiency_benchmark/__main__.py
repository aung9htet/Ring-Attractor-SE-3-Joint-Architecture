"""``python -m rak_energy_efficiency_benchmark COMMAND``::

    run    --controller rak|dls_ik|ccd_ik|mpc_nn_dynamics|pets [--dof 7 | 1-7] [--pairs P] [--threads T]   (defaults: machine.env)
           [--device cpu]
    status [--watch S]           one line per run: done / running / stopped / waiting
    compare                      every result file (CPU and SpiNNaker2 alike): ms/s and J/s (metrics.py)

The speed test (README: "The speed test"), run by run_improved.bash:
    run --controller rak_improved|rak_fast --dof 7 --even-idle-bins
    tune --part improved|fast [--dof 7] [--ticks 100]   the same spikes (improved), and the thread settings
    measure --network exported|improved|fast ...         one network, one process (tune runs it)
    improvement                  rak, rak_improved and rak_fast side by side: ms/s, J/s, reaching

Every run resumes where it stopped and shows a progress bar. ``run_all.bash`` runs them all, one after another (the
power counter covers the whole CPU, so runs must not overlap). Fig. 6c, d: ``python -m robot_comparison figure``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
#: (controller, DoF): 6c is the RAK model on TIAGo 1-7 DoF; 6d every controller on TIAGo 7-DoF
RUNS = [("rak", n) for n in range(1, 8)] + [(c, 7) for c in ("dls_ik", "ccd_ik", "mpc_nn_dynamics", "pets")]
SPEED_TEST = [("rak_improved", 7), ("rak_fast", 7)]          # run_improved.bash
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
    for controller, n in RUNS + SPEED_TEST:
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


def compare_text() -> str:
    """One line per result file: ms/s, J/s (total and above baseline; paced for the CPU), the resources it is for."""

    from . import metrics
    folder = os.path.join(HERE, "results")
    lines = ["%-34s %7s %9s %11s %11s %11s  %s" % ("file", "reaches", "ms/s", "J/s total", "J/s above", "J/s paced", "resources"),
             "%-34s %7s %9s %11s %11s %11s" % ("", "", "(1000=RT)", "", "baseline", "total")]
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json") or name == "resources.json":
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as stream:
            document = json.load(stream)
        wrong = metrics.problems(document)
        if wrong:
            lines.append("%-34s not comparable: %s" % (name, "; ".join(wrong)))
            continue
        m = metrics.run(document)
        lines.append("%-34s %7d %9.1f %11.3g %11.3g %11.3g  %s" % (name, m["reaches"], m["ms_per_s"], m["j_per_s_total"],
                     m["j_per_s_above"], m["j_per_s_total_paced"], document["resources"]["label"]))
    return "\n".join(lines)


def improvement_text() -> str:
    """rak, rak_improved and rak_fast on every DoF each was run on: speed, energy and how well they reach."""

    from . import metrics
    lines = ["%-14s %4s %7s %9s %8s %10s %8s %10s %8s %9s %12s" % (
        "", "DoF", "reaches", "ms/s", "x rak", "J/s above", "x rak", "J/s total", "x rak", "reached", "pos % reach")]
    for n in range(1, 8):
        base = None
        for controller in ("rak", "rak_improved", "rak_fast"):
            path = os.path.join(HERE, "results", "%s_tiago%d.json" % (controller, n))
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as stream:
                document = json.load(stream)
            if metrics.problems(document):
                continue
            m = metrics.run(document)
            rows = document["rows"]
            pos = sorted(100.0 * r["final_error_reach"] for r in rows)[len(rows) // 2]       # median final position error
            if controller == "rak":
                base = m
            ratio = (lambda k: "%.2f" % (m[k] / base[k]) if base else "")
            lines.append("%-14s %4d %7d %9.1f %8s %10.1f %8s %10.1f %8s %6d/%-2d %12.2f" % (
                controller, n, m["reaches"], m["ms_per_s"], ratio("ms_per_s"), m["j_per_s_above"], ratio("j_per_s_above"),
                m["j_per_s_total"], ratio("j_per_s_total"), sum(bool(r["reached"]) for r in rows), len(rows), pos))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rak_energy_efficiency_benchmark", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "status", "compare", "tune", "measure", "improvement"))
    parser.add_argument("--controller", default="rak")
    parser.add_argument("--dof", default="7")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--threads", type=int, default=int(MACHINE.get("THREADS", 8)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--idle-s", type=float, default=float(MACHINE.get("IDLE_S", 10)))
    parser.add_argument("--idle-around-s", type=float, default=float(MACHINE.get("IDLE_AROUND_S", 2)))
    parser.add_argument("--reach-s", type=float, default=float(MACHINE.get("REACH_S", 25)))
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--watch", type=float, default=None)
    parser.add_argument("--even-idle-bins", action="store_true",
                        help="idle recordings in even bins that take --idle-around-s (power.idle_trace)")
    parser.add_argument("--part", choices=("improved", "fast"), default="improved")
    parser.add_argument("--network", choices=("exported", "improved", "fast"), default="improved")
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--any-resources", action="store_true",
                        help="run on a machine not set up as machine.env says (recorded in the result file)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "run":
        from .run import run
        for n in dofs(args.dof):
            print("wrote", run(args.controller, n, args.pairs, args.threads, args.device, args.idle_s, args.max_minutes, args.any_resources,
                                      args.idle_around_s, args.reach_s, args.even_idle_bins))
        return 0
    if args.command == "measure":
        from .tune import measure
        print(json.dumps(measure(args.network, int(args.dof), args.threads, args.ticks)))
        return 0
    if args.command == "tune":
        from .tune import tune
        return tune(args.part, int(args.dof), args.ticks, int(MACHINE.get("FAST_THREADS", 16)))
    if args.command == "improvement":
        print(improvement_text())
        return 0
    if args.command == "compare":
        print(compare_text())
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
