"""``python -m robot_comparison figure``: Fig. 6 -> robot_comparison/figures/ (from the robots' result files)."""

import sys

if __name__ == "__main__":
    if sys.argv[1:] != ["figure"]:
        raise SystemExit("usage: python -m robot_comparison figure")
    from .figure import main
    main()
