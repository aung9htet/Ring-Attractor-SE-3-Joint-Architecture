"""python -m analysis.workspace scene    (model image)    where every part of TIAGo is; checks; robots/tiago/workspace/scene.json
python -m analysis.workspace render   (Kangaroo image)  TIAGo drawn by MuJoCo, with depth and the camera; checks"""

import sys

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("scene", "render"):
        sys.exit(__doc__)
    if sys.argv[1] == "scene":
        from analysis.workspace.scene import main
    else:
        from analysis.workspace.render import main
    sys.exit(main())
