"""Detailed forward stage for the single Figure 1 architecture overview.

Coordinates are absolute on the parent's 1000 by 955 canvas.  The joint-angle
input is (952, 262); left-facing outputs are (779, 366) for pose and (779, 448)
for joint geometry.  The parent supplies the optional predictive encoder and
the external projections to the error/allocation stages.
"""

from __future__ import annotations

from . import draw_figure1_b_final as original
from . import figure1_art as art
from .figure1_alt_circuit import TIAGO_JOINT_ANGLE_LABELS, TIAGO_JOINT_LABELS, angle_ring


INPUT = (952, 262)
POSE_OUTPUT = (779, 366)
GEOMETRY_OUTPUT = (779, 448)


def _motif(c, x, y, number):
    c.rect(x - 6, y - 6.5, 12, 13, "#FFFFFF", art.GREY, .7, rx=1.6)
    c.text(x, y + 3.6, str(number), size=10.6, weight="bold", anchor="middle")


def _projection(c, route, width=1.05, head=True):
    c.path(route, art.STATE, width, head="state" if head else None)


def draw_forward(c, s):
    """Draw the right-hand state/pose stage through the supplied style canvas."""

    c.text(785, 250, "Forward kinematics", size=14.8, weight="bold", anchor="start")

    # Fan out the selected input across the representative joint rings.
    c.line(*INPUT, 812, 262, art.STATE, 1.05)
    ring_by_joint = dict(zip((joint.name for joint in s["chain"].joints), s["positions"]))
    for x, (joint, label) in zip((812, 876, 940), TIAGO_JOINT_LABELS.items()):
        _projection(c, "M%s 262L%s 268" % (x, x), width=.95)
        angle_ring(c, x, 286, ring_by_joint[joint], bounded=True,
                   label=TIAGO_JOINT_ANGLE_LABELS[joint])
        _projection(c, "M%s 307L%s 311" % (x, x), width=.9, head=False)
        c.text(x, 322, label, size=11.2, anchor="middle")
    for x in (844, 908):
        c.text(x, 289, "⋯", size=12, anchor="middle")
    c.line(812, 311, 940, 311, art.STATE, .95)
    _projection(c, "M844 311V340", width=.95)
    _motif(c, 967, 276, 1)

    # The original neural-population glyphs and named computations preserve
    # the information content of the detailed architecture, at overview scale.
    for x in (844, 891, 940):
        original.pop(c, x, 350, art.STATE)
    _projection(c, "M855 350H880")
    _projection(c, "M902 350H929")
    for x, label in ((844, "Fourier"), (891, "Products"), (940, "Sums")):
        c.text(x, 370, label, size=11.2, anchor="middle")
    _motif(c, 970, 350, 3)

    c.rect(790, 389, 186, 133, "#FFFFFF", art.PALE, .9, rx=4)
    c.text(883, 405, "Hand pose", size=12.8, anchor="middle", weight="bold")

    # Kinematics supplies orientation, position anchors and joint geometry.
    _projection(c, "M949 350H958V384H826", head=False)
    _projection(c, "M826 384V414")
    _projection(c, "M924 384V411")
    c.circle(924, 384, 1.4, art.STATE)
    c.circle(958, 372, 1.6, art.STATE)
    _projection(c, "M958 372H980V524H824V528")
    _projection(c, "M873 524V528")
    c.circle(873, 524, 1.3, art.STATE)

    c.rect(798, 415, 73, 78, "#FFFFFF", art.PALE, .8, rx=3)
    art.matrix(c, 804, 439, s["r_tool"], art.STATE, cell=8.8)
    art.triad(c, 850, 451, s["r_tool"], 20, art.STATE)
    c.text(834.5, 475, "Orientation", size=11.2, anchor="middle", weight="bold")
    c.text(834.5, 489, "R", size=10.8, anchor="middle", italic=True)

    # The anchor and bias projections are summarized by motif 5.
    control_height = 24
    c.rect(877, 412, 94, control_height, "#FFFFFF", art.PALE, .8, rx=3)
    _motif(c, 887, 424, 5)
    c.text(897, 422, "Sheet", size=10.6, anchor="start")
    c.text(897, 433.5, "anchoring", size=10.6, anchor="start")
    _projection(c, "M924 436V442")

    c.rect(877, 443, 94, 43, "#FFFFFF", art.PALE, .8, rx=3)
    _motif(c, 887, 452, 4)
    c.text(897, 456, "Position p", size=11.2, anchor="start", weight="bold")
    for x, label, axes in ((898, "xy", (0, 1)),
                           (923, "xz", (0, 2)),
                           (948, "yz", (1, 2))):
        art.plane(c, x, 469, 17, [s["s"][i] / 1.2 for i in axes], art.STATE)
        c.text(x, 483, label, size=10.6, anchor="middle", italic=True)

    c.rect(877, 496, 94, control_height, "#FFFFFF", art.PALE, .8, rx=3)
    _motif(c, 887, 508, 6)
    c.text(897, 505.5, "Sheet activity", size=10.6, anchor="start")
    c.text(897, 517, "regulation", size=10.6, anchor="start")
    _projection(c, "M916 486V495", width=.95)
    _projection(c, "M932 496V487", width=.95)

    # Collect the rotation and position on their shared pose output.
    c.path("M877 471H874V500H794V437", art.STATE, 1.0)
    c.path("M798 437H785V366H779", art.STATE, 1.1)
    c.circle(794, 437, 1.4, art.STATE)
    c.text(777, 359, "R, p", size=11.1, anchor="end", italic=True)

    # Joint geometry: reused axis, lever population, and sensitivity population
    # are the original rich motif-8 vocabulary, rather than a replacement icon.
    c.line(824, 536, 837, 528, art.STATE, .95)
    c.line(824, 536, 815, 525, art.STATE, .95)
    c.line(824, 536, 824, 528, art.STATE, .95)
    c.circle(824, 536, 2, "#FFFFFF", art.STATE, .8)
    original.pop(c, 873, 536, art.STATE)
    original.pop(c, 931, 536, art.STATE)
    _projection(c, "M826 538C848 567 899 567 920 544", width=.9)
    _projection(c, "M884 536H920")
    for x, label in ((824, "aₖ"), (873, "ℓₖ"), (931, "mₖ")):
        c.text(x, 552, label, size=11.4, anchor="middle", italic=True)
    # Group every geometry signal before exporting the tuple; the output does
    # not appear to originate from the reused axis alone.
    c.path("M813 525H807V563H947", art.GREY, .7)
    c.path("M807 542H785V448H779", art.STATE, 1.1)
    c.text(779, 442, "{aⱼ, mⱼ}", size=10.6, anchor="end", italic=True)
    _motif(c, 967, 548, 8)
