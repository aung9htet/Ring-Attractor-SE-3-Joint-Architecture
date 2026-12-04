"""Detailed joint-target stage for the single alternate Figure 1 architecture.

All positions are absolute in the parent figure's 1000-by-955 coordinate space.
The caller supplies its ``CircuitStyle`` canvas and draws the enclosing stage.
The glyphs are schematic, as in the original Figure 1; no new data are made.

External ports are ``CORRECTION_PORT`` (grouped opponent correction inputs),
``TARGET_PORT`` (decoded joint targets, toward the servo), and ``STATE_PORT``
(the matched measured-angle signal from the robot's encoders).  Open circles
denote signal ports.  A filled dot is used only for the measured-state fan-out.
"""

from __future__ import annotations

from . import figure1_art as art
from .draw_figure1_b_final import motif_number, pop
from .figure1_alt_circuit import angle_ring


CORRECTION_PORT = (522.0, 415.0)
TARGET_PORT = (506.0, 184.0)
STATE_PORT = (329.0, 244.0)


def _port(c, point, colour):
    c.circle(*point, 2.0, "#FFFFFF", colour, .85)


def draw_targets(c, s):
    """Draw the setpoint circuit with separate state, correction and servo ports."""
    k = int(s["motor_joint"])
    index = float(s["positions"][k])
    lead = float(s["leads"][k])

    c.text(320, 156, "Joint setpoints", size=15.4, weight="bold", anchor="start")

    # The measured motor-state ring remains unshifted in the predictive variant.
    c.text(366, 211, "Measured angle", size=12, weight="bold", anchor="middle")
    angle_ring(c, 366, 244, index, bounded=True, label="qₖ")
    motif_number(c, 393, 237, 1)
    c.text(329, 230, "q(t)", size=11.6, anchor="middle", italic=True)
    c.line(*STATE_PORT, 348, 244, art.STATE, 1.1, head="state")
    _port(c, STATE_PORT, art.STATE)

    # The measured angle gates both gain populations.
    c.rect(333, 326, 165, 190, "#FFFFFF", art.CORR, .9, rx=4)
    c.path("M366 265V349H450", art.STATE, 1.1)
    for x, strength, label in ((374, .45, "G⁺"), (450, .95, "G⁻")):
        c.line(x, 349, x, 388, art.STATE, 1.1, head="state")
        pop(c, x, 400, art.CORR, strength)
        c.text(x - 10, 428, label, size=14, weight="bold", anchor="end")
        c.line(x, 409, x, 459, art.CORR, 1.05, head="corr")
    c.circle(374, 349, 1.45, art.STATE)
    c.circle(450, 460, 1.45, art.CORR)
    c.text(410, 496, "Opponent gains", size=12.5, weight="bold", anchor="middle")
    motif_number(c, 467, 486, 11)

    # The correction pair modulates the two gains in opposing directions.
    c.line(*CORRECTION_PORT, 498, 415, art.CORR, 1.1, head="corr")
    c.text(485, 420, "±", size=16, anchor="middle")
    _port(c, CORRECTION_PORT, art.CORR)

    # The shifted writes from both gains converge on the setpoint ring.
    c.path("M374 460H474V334H510V244H483", art.CORR, 1.15, head="corr")
    angle_ring(c, 465, 244, index + lead, art.CORR,
               bounded=True, recurrent=False, label="qₖᵗᵃʳ")
    c.text(465, 282, "Setpoint ring", size=12, weight="bold", anchor="middle")
    motif_number(c, 490, 208, 12)

    # Decoding maps target spike counts to a population-vector index, then
    # ring.mapping.angle(index) supplies a physical joint angle to the servo.
    # The operation is a readout; the signal sent onward is the joint target.
    c.rect(423, 172, 78, 24, "#FFFFFF", art.GREY, .85, rx=3)
    c.text(462, 188, "Angle readout", size=11.6, anchor="middle")
    c.line(465, 226, 465, 197, art.CORR, 1.1, head="corr")
    c.line(501, 184, *TARGET_PORT, art.CORR, 1.2)
    _port(c, TARGET_PORT, art.CORR)

