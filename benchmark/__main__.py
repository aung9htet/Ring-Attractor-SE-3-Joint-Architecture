"""The shared command line::

    python -m benchmark status   [MODEL/BENCHMARK | BENCHMARK ...] [--watch S]   how far every run is (host or container)
    python -m benchmark compare  BENCHMARK                                       every model's summary of one benchmark side by side
    python -m benchmark rescore  [MODEL/BENCHMARK ...]                           score stored trials again at the current tolerance

Each model has its own command line: ``python -m experiments.rak``, ``python -m baselines.dls_ik``,
``python -m baselines.mpc_nn_dynamics``, ``python -m baselines.pets``.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import List, Optional

COMMANDS = {"status": "benchmark.status", "compare": "benchmark.compare", "rescore": "benchmark.rescore"}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    command = argv.pop(0)
    module = importlib.import_module(COMMANDS[command])
    parser = argparse.ArgumentParser(prog="python -m benchmark %s" % command)
    module.add_arguments(parser, command)
    return int(module.main(parser.parse_args(argv), command) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
