"""Goal comparison and base-to-wrist correction cascade in the overview."""

from __future__ import annotations

from . import draw_figure1_b_final as glyphs
from . import figure1_art as art
from .figure1_alt_circuit import GOAL_ROTATION, goal_orientation_rings


POSE_INPUT = (751, 366)
GEOMETRY_INPUT = (751, 448)
CORRECTION_OUTPUT = (541, 415)
PORTS = {"pose": POSE_INPUT, "geometry": GEOMETRY_INPUT,
         "corrections": CORRECTION_OUTPUT}


def _arrow(c, path, colour=art.CORR, width=1.1, dash=None):
    head = "goal" if colour == art.GOAL else "state" if colour == art.STATE else "corr"
    c.path(path, colour, width, dash=dash, head=head)


def _joint(c, cy, name):
    c.rect(601, cy - 14, 114, 28, "#FFFFFF", art.mix(art.CORR, .55), .9, rx=5)
    glyphs.pop(c, 621, cy, art.CORR, .7)
    c.text(639, cy + 4.5, "Joint " + name, size=12.3, color=art.INK,
           anchor="start", weight="bold")


def _remaining_error(c, from_y, to_y, label):
    """Connect joint stages by the residual, whose subtraction is drawn in motif 10."""
    start = from_y + 14
    end = to_y - 15
    _arrow(c, f"M658 {start}V{end}", width=1.05, dash="1.3 2.9")
    c.text(646, (start + end) / 2 + 4, label, size=11.5, anchor="end")


def draw_cascade(c, s):
    """Draw the compare/cascade stage at absolute overview coordinates.

    Inputs enter from the right. ``CORRECTION_OUTPUT`` names a grouped pair
    (u_k+, u_k−), not a scalar sum; the short brace at that port is a collection
    mark. Goal ring activity illustrates the declared example pose.
    """
    c.text(546, 284, "Pose error and corrections", size=14.5,
           color=art.INK, anchor="start", weight="bold")

    # The three goal angles supply a rotation calculation. Position is independent.
    c.text(601, 302, "Goal orientation", size=11.6, anchor="middle")
    centers = (560, 601, 642)
    goal_orientation_rings(c, centers, 325, s["goal_lpy"])
    for x in centers:
        c.line(x, 343, x, 346, art.GOAL, 1)
    c.line(560, 346, 642, 346, art.GOAL, 1)
    _arrow(c, "M601 346V354", art.GOAL)
    c.rect(556, 355, 84, 22, "#FFFFFF", art.GOAL, .9, rx=3)
    c.text(598, 370, GOAL_ROTATION, size=11.2, anchor="middle", italic=True)
    _arrow(c, "M640 366H647", art.GOAL)

    c.text(705, 302, "Goal position", size=11.6, anchor="middle")
    glyphs.pop(c, 705, 324, art.GOAL, .65)
    c.text(715, 343, "p*", size=11.8, anchor="start", italic=True)
    _arrow(c, "M705 333V347H658V354", art.GOAL)
    glyphs.motif_number(c, 730, 318, 2)

    # The goal rotation, goal position and estimated pose meet at three ports.
    _arrow(c, "M751 366H670", art.STATE)
    c.circle(658, 366, 11, "#FFFFFF", art.CORR, 1)
    c.text(658, 370.5, "Δ", size=13.1, color=art.CORR, anchor="middle")
    glyphs.motif_number(c, 727, 347, 7)
    c.text(670, 388, "e, d", size=11.7, color=art.CORR, anchor="start", italic=True)
    _arrow(c, "M658 378V391")

    # The remaining error runs in a single vertical series BETWEEN blocks.
    # Geometry enters their right edges and never crosses that central series.
    for cy, name in ((406, "1"), (460, "k"), (522, "n")):
        _joint(c, cy, name)
    _remaining_error(c, 406, 460, "Eₖ")
    _remaining_error(c, 460, 522, "Eₙ")
    glyphs.motif_number(c, 683, 426, 10)

    c.line(735, 406, 735, 522, art.STATE, 1.05)
    c.line(751, 448, 735, 448, art.STATE, 1.05)
    for cy in (406, 460, 522):
        _arrow(c, f"M735 {cy}H716", art.STATE)
    for y in (448, 460):
        c.circle(735, y, 1.4, art.STATE)
    glyphs.motif_number(c, 726, 536, 8)

    # Only joint k's correction pair is expanded. Its two channels follow
    # nested, disjoint routes to the collection brace at the output port.
    _arrow(c, "M601 453H594V400H580")
    _arrow(c, "M601 467H588V430H580")
    glyphs.pop(c, 568, 400, art.CORR, .35)
    glyphs.pop(c, 568, 430, art.CORR, .9)
    c.text(568, 389, "uₖ⁺", size=11.8, color=art.CORR, anchor="middle")
    c.text(568, 449, "uₖ⁻", size=11.8, color=art.CORR, anchor="middle")
    glyphs.motif_number(c, 567, 457, 9)
    c.line(558, 400, 545, 400, art.CORR, 1.05)
    c.line(558, 430, 545, 430, art.CORR, 1.05)
    c.path("M550 392H545V438H550", art.GREY, .95)
    # Short grouped port is a vector-valued connection, not a summing node.
    c.line(541, 415, 545, 415, art.GREY, .95)

