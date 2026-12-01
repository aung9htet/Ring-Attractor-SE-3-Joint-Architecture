"""``python -m rak_inference simulator [--chain tiago7] [--gazebo] [--stub]``: the browser demo (http://localhost:8765/):
set a pose goal and watch an arm reach it with the RAK model, its exact cascade, DLS IK or the Jacobian transpose.
``docker/run.bash sim -- 'python3 -B -m rak_inference simulator --chain tiago7'``.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "simulator":
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    from .simulator import command
    parser = argparse.ArgumentParser(prog="python -m rak_inference simulator")
    command.add_arguments(parser, "simulator")
    return int(command.main(parser.parse_args(argv[1:]), "simulator") or 0)


if __name__ == "__main__":
    raise SystemExit(main())
