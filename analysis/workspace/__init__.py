"""The 3-D TIAGo of draft Fig. 7 (``python -m analysis.workspace scene|render``) and the reach ball drawn around it.

``scene`` (model image: ROS, xacro, the TIAGo description) places every visual part of TIAGo for one joint pose and
checks it against the arm's chain; ``render`` (Kangaroo image: MuJoCo) draws it, with depth, and checks the camera.
Both write to ``robots/tiago/workspace/``; ``analysis/fig7.py`` only reads those files. Pictures, not results.
"""
