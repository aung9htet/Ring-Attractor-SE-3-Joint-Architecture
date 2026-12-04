"""Draw the hand trajectories, unified control loop and population motifs.

The original benchmark data, robot reference and neural glyphs supply the artwork.
Panel b arranges the robot and network in signal order within one frame.

Run ``python3 -m analysis architecture_alt`` on the host.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..common import DATA, FIGURES, ensure_dirs
from .draw_figure1_b_final import FigureArt, inline_svg
from .figure1_alt_circuit import PALETTE, TIAGO_JOINT_LABELS, CircuitStyle, robot_photo
from .figure1_alt_motifs import CAPTION_NOTES, draw_strip
from .figure1_alt_paths import make as make_paths
from .figure1_art import CORR, STATE, f, get_data
from .figure1_overview_cascade import PORTS as CASCADE_PORTS, draw_cascade
from .figure1_overview_forward import GEOMETRY_OUTPUT, INPUT as FORWARD_INPUT, POSE_OUTPUT, draw_forward
from .figure1_overview_targets import CORRECTION_PORT, TARGET_PORT, draw_targets


WIDTH_MM, HEIGHT_MM = 178, 170
INK = "#202124"
ASSETS = Path(__file__).with_name("assets")
LEFT, STAGE_SHIFT = 297, 46
CONTENT_TOP_SHIFT = 28
ARCHITECTURE_BOTTOM = 569 - STAGE_SHIFT
STRIP_Y = ARCHITECTURE_BOTTOM + 8
STRIP_SCALE = 1.0
STRIP_X = 307 + (681 - (165 * 4 + 9) * STRIP_SCALE) / 2
ROBOT_X, ROBOT_Y, ROBOT_SCALE = 511, 26, .60
HARDWARE_BOTTOM = ROBOT_Y + 268 * ROBOT_SCALE
SERVO_LEFT = ROBOT_X + 22 * ROBOT_SCALE
ENCODER_X = ROBOT_X + 271 * ROBOT_SCALE
ENCODER_RIGHT = ROBOT_X + 287 * ROBOT_SCALE

CAPTION = (
    "Fig. 1 | Ring-attractor kinematics for closed-loop reaching. "
    "a, Recorded hand trajectories for Gazebo target pair 0, with common axes "
    "and view. Open circles, filled squares and open stars denote starts, ends "
    "and goals, respectively. Coordinates are in millimetres. "
    "b, The joint servo moves the robot toward the decoded joint setpoints. "
    "The encoders return the measured angles q(t), with one angle in radians "
    "for each of the n joints. Three example kinematic rings correspond to the "
    "shoulder q₁ (arm_1_joint), elbow q₄ (arm_4_joint), and last wrist axis q₇ "
    "(arm_7_joint) marked on the robot. k indexes the joint shown in the setpoint circuit. "
    "The OR block shows the two model variants feeding forward kinematics. "
    "RAK uses measured q_k and shares the joint-state rings with the setpoint circuit. "
    "RAK with predictive encoding adds the previous servo-side velocity command "
    "times lead time tau_k, subject to joint bounds. Separate measured-angle rings "
    "supply the setpoint circuit in this variant. "
    "Matching q(t) terminals identify the measured angles supplied to the setpoint circuit. "
    "Each kinematic ring feeds Fourier features for its angle. Product and sum "
    "populations compose the joint and fixed rotations to form the cumulative "
    "link rotations R_j. Hand orientation is R = R_n R_tool, where R_tool is the "
    "fixed tool rotation. Hand position is p = o_1 + Σ_j R_j o_(j+1), where "
    "o_(j+1) is the next joint or tool offset in link j's frame. The position "
    "cells encode the offset sum in workspace coordinates. The estimated hand "
    "pose is (R, p). The link states also supply joint geometry a_k, m_k. "
    "Coordinate anchoring (5) drives the three hand-position sheets (4), and "
    "level cells (6) regulate their activity. The goal-position input summarizes a separate "
    "set of sheets. Three goal rings encode desired lift α*, "
    "pitch β*, and yaw γ*. Their Fourier features supply the goal rotation "
    "R* = R_z(γ*) R_y(β*) R_x(α*). The comparator uses this rotation and the "
    "separately supplied goal position p* to compute hand pose errors. "
    "From base to wrist, joint k uses its own geometry and the incoming residual "
    "E_k. It subtracts the effect of its proposed step to produce E_(k+1). "
    "Dotted links omit intermediate joint stages. Joint k "
    "illustrates the setpoint circuit used for every joint. Its measured-angle "
    "ring gates both gains and inhibits outward correction near a joint limit. "
    "The correction pair biases the opposing gain writes "
    "to the setpoint ring. The controller decodes the setpoint in radians from "
    "spike counts and sends it to the servo. If the setpoint ring is silent, "
    "the controller supplies the measured angle as the setpoint. Robot photograph by "
    "Jérôme Kirchhoff, TU Darmstadt. Joint and pose markers are schematic. "
    "c, Twelve population motifs keyed by the numbers in b."
)


class PrintArt(FigureArt):
    """Use editable labels, a print-size floor and consistent arrowheads."""

    def __init__(self):
        super().__init__(HEIGHT_MM, minfont=10.6)
        # The nested Matplotlib SVG uses xlink for reusable path markers.
        self.parts[0] = self.parts[0].replace('<svg ', '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
        self.parts[0] = self.parts[0].replace(
            'font-family="DejaVu Sans, Arial, sans-serif"',
            'font-family="Arial, Liberation Sans, Helvetica, sans-serif"')

    def definitions(self):
        definitions = super().definitions()
        for old, new in PALETTE:
            definitions = definitions.replace(f'fill="{old}"', f'fill="{new}"')
        return definitions.replace('markerWidth="5" markerHeight="5"',
                                   'markerWidth="5.4" markerHeight="5.4"').replace(
                                       "M0 0L10 5L0 10L2.5 5Z", "M0 0L10 5L0 10Z")

    def text(self, x, y, value, **kwargs):
        kwargs["color"] = INK
        super().text(x, y, value, **kwargs)

    def layer(self, identity, title):
        self.add('<g id="%s" aria-label="%s">' % (identity, title))

    def end_layer(self):
        self.add('</g>')


def draw_robot(c):
    """Use the existing annotated photograph and vertically aligned action and sensing."""
    c.group(f"translate({ROBOT_X} {ROBOT_Y}) scale({ROBOT_SCALE})")
    robot_photo(c)
    for x, label, colour in ((22, "Joint servo", CORR), (255, "Joint encoders", STATE)):
        c.rect(x, 83, 32, 185, "#FFFFFF", colour, 1.1, rx=3)
        center = x + 16
        c.group(f"rotate(-90 {center} 175.5)")
        c.text(center, 180.5, label, size=13, anchor="middle", weight="bold")
        c.end()
    c.line(54, 222, 109, 222, CORR, 1.4, head="corr")
    c.line(232, 222, 254, 222, STATE, 1.3, head="state")
    c.end()


def draw_encoder_routes(c):
    """Show the alternative angle inputs for the two model variants."""
    c.rect(711, 86, 256, 86, "#FFFFFF", STATE, .95, rx=4)
    c.text(726, 111, "RAK", size=12.4, anchor="start", weight="bold")
    c.text(726, 154, "RAK, predictive encoding", size=12.4, anchor="start", weight="bold")
    c.text(921, 111, "qₖ", size=13, anchor="middle")
    c.text(921, 154, "qₖ + τₖq̇ₖᶜᵐᵈ", size=13, anchor="middle")
    c.line(726, 129, 819, 129, "#AAB2B7", .8)
    c.line(859, 129, 952, 129, "#AAB2B7", .8)
    c.text(839, 133, "OR", size=11.8, anchor="middle", weight="bold")

    c.line(ENCODER_RIGHT, 129, 710, 129, STATE, 1.25, head="state")
    x, y = FORWARD_INPUT
    c.line(x, 172, x, y - STAGE_SHIFT, STATE, 1.25, head="state")
    c.text(x - 9, 187, "Joint angles q", size=11.4, anchor="end")

    # The matching terminal beside the measured-angle ring carries the same signal.
    c.line(ENCODER_X, HARDWARE_BOTTOM, ENCODER_X, 198, STATE, 1.15)
    c.circle(ENCODER_X, 198, 2.1, "#FFFFFF", STATE, 1)
    c.text(ENCODER_X, 212, "q(t)", size=10.8, anchor="middle")


def draw_architecture(canvas, snapshot):
    """Place the loop around one robot with a local connector between stages."""
    canvas.layer("panel-b", "b Closed-loop architecture")
    c = CircuitStyle(canvas)
    c.text(313, 48, "b", size=17, weight="bold", anchor="start")
    c.text(337, 47, "Closed-loop architecture", size=15.3, weight="bold", anchor="start")
    c.rect(307, 60, 681, ARCHITECTURE_BOTTOM - 60,
           "#FFFFFF", "#AAB2B7", .95, rx=4)

    canvas.layer("robot-and-hardware", "Robot, joint servo and joint encoders")
    draw_robot(c)
    canvas.end_layer()
    canvas.layer("encoder-routes", "RAK or RAK with predictive encoding")
    draw_encoder_routes(c)
    canvas.end_layer()
    c.group(f"translate(0 {-STAGE_SHIFT})")
    canvas.layer("state-and-pose", "Forward kinematics")
    draw_forward(c, snapshot)
    canvas.end_layer()
    canvas.layer("correction-cascade", "Pose error and correction cascade")
    draw_cascade(c, snapshot)
    canvas.end_layer()
    canvas.layer("joint-targets", "Joint setpoint generation")
    draw_targets(c, snapshot)
    canvas.end_layer()

    c.line(*POSE_OUTPUT, *CASCADE_PORTS["pose"], STATE, 1.1)
    c.line(*GEOMETRY_OUTPUT, *CASCADE_PORTS["geometry"], STATE, 1.1)
    c.line(*CASCADE_PORTS["corrections"], *CORRECTION_PORT, CORR, 1.1)
    c.end()
    x, y = TARGET_PORT
    y -= STAGE_SHIFT
    c.line(x, y, SERVO_LEFT, y, CORR, 1.2, head="corr")
    c.text(SERVO_LEFT - 5, y - 15, "qᵗᵃʳ (rad)", size=11.2, anchor="end")
    canvas.end_layer()


def render(svg_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    poppler = shutil.which("pdftoppm")
    if not chrome or not poppler:
        raise RuntimeError("PDF/PNG export needs Chrome/Chromium and Poppler; the editable SVG is already saved")
    html = ('<!doctype html><html><head><meta charset="utf-8"><title>fig1_model_alt</title>'
            '<style>@page{size:178mm 170mm;margin:0}html,body{margin:0;padding:0;'
            'width:178mm;height:170mm}svg{display:block}</style></head><body>'
            + svg_path.read_text(encoding="utf-8") + '</body></html>')
    with tempfile.TemporaryDirectory(prefix="rak_fig1_alt_") as folder:
        page = Path(folder) / "figure.html"
        page.write_text(html, encoding="utf-8")
        profile = Path(folder) / "chrome"
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu",
                        "--disable-dev-shm-usage", "--user-data-dir=" + str(profile),
                        "--no-pdf-header-footer", "--print-to-pdf=" + str(svg_path.with_suffix(".pdf")),
                        page.as_uri()], check=True, capture_output=True, text=True, timeout=45)
    subprocess.run([poppler, "-r", "600", "-png", "-singlefile", str(svg_path.with_suffix(".pdf")),
                    str(svg_path.with_suffix(""))], check=True, capture_output=True)


def draw():
    ensure_dirs()
    c, s = PrintArt(), get_data()
    c.add('<title>RAK closed-loop architecture and reaching trajectories</title>'
          '<desc>Stored target-0 trajectories, one closed-loop architecture with a robot '
          'photograph and editable annotations, and twelve population motifs.</desc>')
    c.group(f"translate(0 {-CONTENT_TOP_SHIFT})")
    c.layer("panel-a", "a Recorded target-0 hand paths")
    c.text(8, 48, "a", size=17, weight="bold", anchor="start")
    c.text(30, 47, "Hand trajectories", size=15.3, weight="bold", anchor="start")
    hand_height_mm = 160
    hand = make_paths(width_mm=52.9, height_mm=hand_height_mm, rows=6, cols=1, legend=True)
    c.add(inline_svg(hand, 0, 70, LEFT, hand_height_mm * 1000 / WIDTH_MM))
    c.end_layer()

    draw_architecture(c, s)
    c.layer("panel-c", "c Population motifs")
    c.group('translate(%s %s) scale(%s) translate(0 -612)' %
            (f(STRIP_X), f(STRIP_Y), f(STRIP_SCALE)))
    draw_strip(CircuitStyle(c), s, 4)
    c.end()
    c.end_layer()
    c.end()
    # Replace the old mathematical joint-effect shorthand with its direct label.
    c.parts = [part.replace('>hₖsₖ</text>', '>Joint effect</text>') for part in c.parts]
    svg_path = FIGURES / "fig1_model_alt.svg"
    c.save(svg_path)
    manifest = {
        "figure": "fig1_model_alt", "dimensions_mm": [WIDTH_MM, HEIGHT_MM],
        "basis": "Recorded Figure 1 trajectories, annotated robot photograph, circuit glyphs and twelve motif drawings",
        "panels": {"a": "Original target-0 trajectories; no path-ratio annotations",
                   "b": "Unified closed loop with robot, measured and optional lead-written inputs, state/pose, corrections, and joint targets",
                   "c": "Twelve original population motifs with the identifiers used in b"},
        "diagram_label_pt_range": [min(c.fonts), max(c.fonts)],
        "tiago_joint_examples": TIAGO_JOINT_LABELS,
        "accessibility": "Black text, named signals, distinct path styles and markers, and an explicit OR between the two variants",
        "photograph": {
            **json.loads((ASSETS / "tiago_user_cutout.source.json").read_text()),
            "original": json.loads((ASSETS / "tiago_waving.source.json").read_text()),
            "placement": "Whole photographed robot, upright, with transparent background and editable joint and pose labels",
        },
        "prediction_wiring": "The optional lead uses measured angles and the previous servo-side velocity command. The baseline shares joint-state rings between kinematics and motor gating. The lead variant writes the two sets of rings separately.",
        "servo_command": "Joint setpoint in radians decoded from setpoint-ring spike counts. The measured angle supplies the setpoint when the ring is silent.",
        "model_reference": "Supplementary Information provided by the authors, Steps 1–8. Joint targets follow Steps 6–7 and the implementation in rak_inference/model.py and rak_inference/session.py.",
        "motif_caption_notes": CAPTION_NOTES,
        "fourier_encoding": {"features": ["cos(q_k)", "sin(q_k)"], "angular_harmonic": 1,
                             "basis_source": "rak_training/model/network/forward.py:132"},
        "caption_file": "analysis/source_data/fig1_model_alt_caption.txt",
        "guidelines": ["https://www.nature.com/natmachintell/submission-guidelines/aip-and-formatting",
                       "https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/"],
        "rebuild": "python3 -m analysis architecture_alt",
    }
    (DATA / "figure1_model_alt_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (DATA / "fig1_model_alt_caption.txt").write_text(CAPTION + "\n")
    render(svg_path)
    print("Wrote fig1_model_alt.{svg,pdf,png} with one closed-loop architecture panel at 178 × 170 mm")


if __name__ == "__main__":
    draw()
