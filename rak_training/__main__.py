"""``python -m rak_training COMMAND`` (in the model image: ``docker/run.bash nest -- '...'``)::

    calibrate {value_populations | bounded_readouts | sheet_anchor | ramp_readout | shift_cells | observer | all}
                              the decoders every network is built with (rak_training/calibration/artifacts/; ~75 min)
    train NAME [NAME ..] | all    build rak_robot_config/NAME and save it to rak_robot_config/NAME/trained/
    verify NAME [NAME ..] | all   is trained/ exactly the build? every connection and every output of 60 ticks
    export NAME [NAME ..] | all   trained/ in a plain form for other hardware (SpiNNaker2): trained/export/
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "calibrate":
        from .calibration import command
        parser = argparse.ArgumentParser(prog="python -m rak_training calibrate")
        command.add_arguments(parser, "calibrate")
        return int(command.main(parser.parse_args(argv[1:]), "calibrate") or 0)
    if argv and argv[0] == "verify-one":                  # one process of verify (verify.py)
        from .verify import one
        with open(argv[3], "w", encoding="utf-8") as stream:
            json.dump(one(argv[1], argv[2]), stream)
        return 0
    parser = argparse.ArgumentParser(prog="python -m rak_training", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "verify", "export"))
    parser.add_argument("names", nargs="+", help="rak_robot_config folders, or all")
    args = parser.parse_args(argv)
    import rak_robot_config
    names = rak_robot_config.names() if args.names == ["all"] else args.names
    if args.command == "train":
        from .train import train
        for name in names:
            print("trained", name, "->", train(name), flush=True)
        return 0
    if args.command == "export":
        from .export import export
        for name in names:
            print("exported", name, "->", export(name), flush=True)
        return 0
    from .verify import verify
    return 0 if all([verify(name) for name in names]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
