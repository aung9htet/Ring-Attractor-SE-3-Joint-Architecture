"""``python -m experiments.supplementary.resolution COMMAND`` (README.md; ``run.bash`` runs the whole study)::

    tune                                   exactness at 0.1 ms, then threads and OpenMP (fast image, pinned machine)
    run --config NAME [--dof 1-7]          one configuration's runs (fast image, pinned machine, threads from tune)
    status [--watch S]                     one line per (configuration, DoF): done / running / stopped / waiting
    table                                  every run beside the paper's: reached, errors, ms/s, J/s
    select                                 the coarsest step that reaches as well as the paper's -> selected.yaml
    measure --network exported|improved --dof N --threads T --ticks K --resolution R     one tune process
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
    parser.add_argument("--config")
    parser.add_argument("--dof", default="1-7")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--network", choices=("exported", "improved"), default="improved")
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--resolution", type=float, default=0.1)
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
        print(json.dumps(measure(args.network, int(args.dof), args.threads, args.ticks, args.resolution)))
        return 0
    if args.command == "run":
        import os

        from rak_energy_efficiency_benchmark.run import run

        from .study import RESULTS
        plan = load()
        if args.config not in plan["configs"]:
            parser.error("--config: one of %s" % ", ".join(plan["configs"]))
        folder = os.path.join(args.results_dir or RESULTS, args.config)
        for n in dofs(args.dof):
            print("wrote", run("rak", n, pairs=args.pairs or plan["pairs"], threads=args.threads, idle_s=plan["idle_s"],
                               any_resources=args.any_resources, idle_around_s=plan["idle_around_s"],
                               reach_s=plan["reach_s"], even_idle_bins=True, config=args.config, results_dir=folder))
        return 0
    if args.command == "table":
        print(table_text())
        return 0
    if args.command == "select":
        print("selected:", select())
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
