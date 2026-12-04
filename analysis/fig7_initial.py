"""Draft Fig. 7 from the stored runs (the 30 test targets, kinematic seeds 1-3): see ``analysis/fig7.py``."""

from .fig7 import draw_source


def draw() -> None:
    """``python -m analysis figure fig7_initial``."""

    draw_source("initial")
