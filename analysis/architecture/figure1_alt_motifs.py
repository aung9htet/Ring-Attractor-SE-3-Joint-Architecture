"""Detailed Figure 1 motifs with concise labels and explicit limit gating."""

from __future__ import annotations

from .figure1_alt_circuit import GOAL_ROTATION, angle_ring, goal_orientation_rings
from .figure1_art import CORR, GOAL, GREY, STATE, mix
from .figure1_population_strip import DRAWERS, arrow, cells, draw_strip as _draw_original_strip, txt


# Exact matches are deliberate: a component name shared with another tile must
# not disappear merely because an explanatory phrase contains the same word.
OMITTED_LABELS = frozenset({
    "Representative circuits, reused across the controller",
    "Sensory angle input",
    "Task goal",
    "Reused along the chain",
    "Packet location",
    "Homeostatic feedback",
    "discrepancy",
    "(offset)",
    "(reused)",
    "u⁺, u⁻ ∈ [0, 1]",
    "Outward inhibition",
    "Remaining error",
    "3 windows",
})


CAPTION_NOTES = {
    "overview": (
        "The twelve motifs are schematic reusable circuits; they are not "
        "serial stages or recordings of measured neural activity."
    ),
    "1": "Joint-state rings encode measured angles, or lead-adjusted angles on the predictive kinematic path.",
    "2": "Goal lift α*, pitch β*, and yaw γ* each have a dedicated ring. Their Fourier features supply the goal rotation calculation. Position p* is provided separately.",
    "3": "Fourier populations encode the cosine and sine of each kinematic input angle. These features and the product and sum motifs are reused along the arm's chain.",
    "5": "Coordinate-anchor and bias populations control the sheet packet location.",
    "6": "Sheet activity is regulated by feedback through the level cells and set point.",
    "7": "The orientation discrepancy e and position offset d encode the pose error.",
    "8": "The joint axis is a reused geometric signal, not a separate dedicated population.",
    "9": (
        "The two shares encode positive and negative corrections in [0, 1]. "
        "Measured-angle rings inhibit the outward share near each joint limit."
    ),
    "10": "Subtracting the joint effect leaves the residual error for the next joint.",
    "12": (
        "The angle decoder maps the population-vector index from three control "
        "ticks of setpoint-ring spikes to a setpoint in radians. The pitch display "
        "ring and non-spiking readouts are separate branches."
    ),
}


class _ComponentLabels:
    """Forward all drawing operations unchanged, filtering exact prose labels."""

    def __init__(self, canvas):
        self.canvas = canvas

    def __getattr__(self, name):
        return getattr(self.canvas, name)

    def text(self, x, y, value, *args, **kwargs):
        if str(value) in OMITTED_LABELS:
            return None
        if value == "sin/cos":
            value = "Fourier"
        elif value == "Task-goal":
            value = "Goal-pose"
        elif value == "Position error":
            value = "Position"
        elif value == "Sensitivity":
            x, y = 127, 106
        if not args and kwargs.get("weight") == "bold":
            kwargs["size"] = max(11.8, kwargs.get("size", 0))
        return self.canvas.text(x, y, value, *args, **kwargs)

    def heading(self, x, y, _letter, title):
        self.canvas.heading(x, y, "c", title)


def _joint_state_motif(c, snapshot):
    index = snapshot["positions"][snapshot["motor_joint"]]
    txt(c, 17, 77, "qₖ", STATE, size=12.5)
    arrow(c, 29, 73, 64, 73, STATE)
    angle_ring(c, 84, 73, index, bounded=True)


def _goal_pose_motif(c, snapshot):
    centers = (25, 78, 131)
    goal_orientation_rings(c, centers, 54, snapshot["goal_lpy"])
    for x in centers:
        c.line(x, 74, x, 81, GOAL, .9)
    c.line(25, 81, 131, 81, GOAL, .9)
    arrow(c, 58, 81, 58, 92, GOAL)
    c.rect(12, 93, 92, 20, "#FFFFFF", GOAL, .8, rx=3)
    txt(c, 58, 107, GOAL_ROTATION, GOAL, italic=True)
    cells(c, 129, 103, GOAL)
    txt(c, 58, 127, "Orientation", GOAL)
    txt(c, 129, 127, "Position p*", GOAL)


def _correction_motif(c, _snapshot):
    """Show the two correction halves and their respective outward limit gates."""
    txt(c, 78, 46, "Residual and geometry")
    c.path("M78 51V58H43V64", CORR, .9, head="corr")
    c.path("M78 58H114V64", CORR, .9, head="corr")
    c.circle(78, 58, 1.2, CORR)
    for x, sign in ((43, "⁺"), (114, "⁻")):
        cells(c, x, 75, CORR)
        txt(c, x, 96, "u" + sign, size=13)
    for x, stop, label in ((14, 31, "Upper limit"), (143, 126, "Lower limit")):
        c.path(f"M{x} 101V75H{stop}", GREY, .85, dash="2 2")
        c.line(stop, 70, stop, 80, GREY, 1)
        txt(c, x, 114, label, anchor="start" if x < stop else "end")


def _pose_error_motif(c, snapshot):
    DRAWERS[6](c, snapshot)
    for x in (39, 118):
        txt(c, x - 22, 43, "Hand")
        txt(c, x + 22, 43, "Goal")


def _opponent_gain_motif(c, snapshot):
    index = snapshot["positions"][snapshot["motor_joint"]]
    angle_ring(c, 79, 51, index, bounded=True, label="qₖ")
    arrow(c, 63, 66, 51, 74, STATE)
    arrow(c, 95, 66, 107, 74, STATE)
    cells(c, 45, 84, CORR)
    cells(c, 113, 84, CORR)
    txt(c, 45, 104, "G⁺", CORR, size=12)
    txt(c, 113, 104, "G⁻", CORR, size=12)
    c.circle(79, 115, 1.6, CORR)
    c.line(79, 119, 79, 115, CORR, .9)
    arrow(c, 77, 113, 54, 93, CORR)
    arrow(c, 81, 113, 104, 93, CORR)
    txt(c, 58, 112, "+", CORR, size=12)
    txt(c, 100, 112, "−", CORR, size=13)
    txt(c, 79, 128, "u⁺ − u⁻", CORR)


def _output_motif(c, snapshot):
    k = snapshot["motor_joint"]
    setpoint = snapshot["positions"][k] + snapshot["leads"][k]
    angle_ring(c, 24, 54, setpoint, CORR, bounded=True, recurrent=False)
    txt(c, 24, 85, "Setpoint", CORR)
    arrow(c, 43, 54, 57, 54, CORR)
    c.rect(60, 45, 63, 18, '#FFFFFF', mix(CORR, .55), .7, rx=2)
    txt(c, 91, 58, "Decode", CORR)
    arrow(c, 125, 54, 137, 54, CORR)
    txt(c, 146, 58, "qᵗᵃʳ", CORR)

    cells(c, 24, 95, GREY)
    txt(c, 24, 112, "Norm", GREY)
    arrow(c, 35, 95, 63, 95, GREY)
    angle_ring(c, 83, 95, 100, GREY, recurrent=False)
    txt(c, 105, 99, "Pitch", GREY, anchor="start")

    c.rect(17, 115, 16, 12, '#FFFFFF', GREY, .8, rx=2)
    txt(c, 25, 125, "∫", GREY)
    arrow(c, 4, 121, 14, 121, GREY)
    txt(c, 42, 125, "Non-spiking readout", GREY, anchor="start")


def draw_strip(c, s, cols=4):
    drawers = [*DRAWERS]
    drawers[0] = _joint_state_motif
    drawers[1] = _goal_pose_motif
    drawers[6] = _pose_error_motif
    drawers[8] = _correction_motif
    drawers[10] = _opponent_gain_motif
    drawers[11] = _output_motif
    return _draw_original_strip(_ComponentLabels(c), s, cols, drawers=drawers,
                                title_line_height=16)
