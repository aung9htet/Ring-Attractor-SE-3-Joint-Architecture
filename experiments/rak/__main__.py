"""``python -m experiments.rak COMMAND`` (in the model image, or beside a Gazebo for reach_gazebo)::

    benchmark NAME [options]   run one of the RAK model's experiments (command.py lists every NAME and its options)
    summarise NAME             recompute results/ring_attractor_kinematics/NAME/summary.json from its run files

``python -m benchmark status`` shows how far every run of every model is.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("benchmark", "summarise"):
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    from . import command
    name = argv.pop(0)
    parser = argparse.ArgumentParser(prog="python -m experiments.rak %s" % name)
    command.add_arguments(parser, name)
    return int(command.main(parser.parse_args(argv), name) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
