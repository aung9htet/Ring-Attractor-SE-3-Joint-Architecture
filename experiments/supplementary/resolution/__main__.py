"""``python -m experiments.supplementary.resolution COMMAND`` (README.md; ``run.bash`` runs the whole study)::

    tune                                   threads and OpenMP for the lean loop (fast image, pinned machine)
    run --settings NAME [--dof 1-7]        one inference setting's runs (fast image, pinned machine, threads from tune)
    status [--watch S]                     one line per (settings, DoF): done / running / stopped / waiting
    table                                  every run beside the paper's: reached, errors, ms/s, J/s
    select                                 the coarsest step that reaches as well as the paper's -> selected.yaml
    measure --config NAME --settings NAME --threads T --ticks K     one tune process
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import List, Optional

from .study import load, select, status_text, table_text


def dofs(text: str) -> List[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(",")]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.supplementary.resolution", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tune", "run", "status", "table", "select", "measure"))
    parser.add_argument("--config", default="tiago_7_dof", help="measure: the rak_robot_config network")
    parser.add_argument("--settings", help="run, measure: the inference settings (rak_inference/settings/)")
    parser.add_argument("--dof", default="1-7")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--pairs", type=int, default=None, help="fewer reaches (a smoke test; default experiment.yaml)")
    parser.add_argument("--results-dir", default=None, help="write elsewhere (a smoke test)")
    parser.add_argument("--any-resources", action="store_true", help="a machine not set up as machine.env says")
    parser.add_argument("--watch", type=float, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "tune":
        from .tune import tune
        return tune()
    if args.command == "measure":
        from .tune import measure
        print(json.dumps(measure(args.config, args.settings, args.threads, args.ticks)))
        return 0
    if args.command == "run":
        import os

        from experiments.energy.run import run

        from .study import RESULTS
        plan = load()
        if args.settings not in plan["settings"]:
            parser.error("--settings: one of %s" % ", ".join(plan["settings"]))
        folder = os.path.join(args.results_dir or RESULTS, args.settings)
        for n in dofs(args.dof):
            print("wrote", run("rak", n, pairs=args.pairs or plan["pairs"], threads=args.threads, idle_s=plan["idle_s"],
                               any_resources=args.any_resources, idle_around_s=plan["idle_around_s"],
                               reach_s=plan["reach_s"], even_idle_bins=True, settings=args.settings, results_dir=folder))
        return 0
    if args.command == "table":
        print(table_text())
        return 0
    if args.command == "select":
        print("selected:", select())
        return 0
    import shutil
    while True:
        block = time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + status_text()
        if args.watch and sys.stdout.isatty():
            rows = shutil.get_terminal_size().lines
            if block.count("\n") + 2 > rows:                # too tall to redraw in place: the summary only
                block = block.split("\n\nEach run")[0] + "\n\n(the list of every run: a taller window, or no --watch)"
            sys.stdout.write("\033[H\033[2J")              # clear and redraw, never scrolling
        print(block, flush=True)
        if not args.watch:
            return 0
        try:
            time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
