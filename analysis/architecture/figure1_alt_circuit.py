"""Print styling and the editable robot illustration shared by alternate Figure 1."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

from benchmark.geometry.chains import TIAGO_ARM
from rak_training.model.neurons.ring_layout import RingMap

from . import figure1_art as art
from .draw_figure1_b_final import mini_ring
from .snapshot import RING_N


INK = "#202124"
STATE, GOAL, CORR = "#2C656B", "#91651E", "#68517D"
GREY, PALE, SOFT = "#59636A", "#AAB2B7", "#F5F6F7"
ASSETS = Path(__file__).with_name("assets")
PALETTE = (
    (art.STATE, STATE), (art.GOAL, GOAL), (art.CORR, CORR),
    (art.INK, INK), (art.GREY, GREY), (art.PALE, PALE),
    (art.SOFT, SOFT),
)
ANGLE_RING_RADIUS = 15.5
GOAL_ROTATION = "R*(α*, β*, γ*)"
TIAGO_JOINT_LABELS = {
    "arm_1_joint": "Shoulder",
    "arm_4_joint": "Elbow",
    "arm_7_joint": "Wrist",
}
SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
TIAGO_JOINT_ANGLE_LABELS = {
    name: "q" + str(number).translate(SUBSCRIPT_DIGITS)
    for number, (name, *_) in enumerate(TIAGO_ARM, start=1)
    if name in TIAGO_JOINT_LABELS
}


def _rgb(value):
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


@lru_cache(maxsize=256)
def _colour(value):
    """Remap each original hue and its white blends without changing geometry."""
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        return value
    if value.upper() in ("#FFFFFF", "#000000"):
        return value
    rgb = _rgb(value)
    choices = []
    for before, after in PALETTE:
        source = _rgb(before)
        delta = tuple(255 - c for c in source)
        blend = max(0., min(.985, sum((a - b) * d for a, b, d in zip(rgb, source, delta)) /
                            max(1., sum(d * d for d in delta))))
        error = sum((a - (b + blend * d)) ** 2 for a, b, d in zip(rgb, source, delta))
        choices.append((error, after, blend))
    error, target, blend = min(choices)
    # Preserve fixed neutral shades used by the servo and sheet backgrounds.
    if error > 200:
        return value
    return art.mix(target, blend)


class CircuitStyle:
    """Adapt the original rich glyphs to black labels and restrained colour.

    This proxy deliberately leaves coordinates, text sizes and parent transform
    accounting to the supplied canvas.  It can also wrap the original motif
    strip to give the overview and the motifs one visual vocabulary.
    """

    def __init__(self, canvas):
        self.canvas = canvas

    def __getattr__(self, name):
        return getattr(self.canvas, name)

    def text(self, x, y, value, size=13, color=art.INK, **kwargs):
        # Direct labels and outlines carry the signal meaning in grayscale.
        return self.canvas.text(x, y, value, size=size, color=INK, **kwargs)

    def path(self, d, color=art.GREY, lw=1, fill="none", dash=None, head=None):
        return self.canvas.path(d, _colour(color), lw, fill=_colour(fill), dash=dash, head=head)

    def line(self, x, y, xx, yy, color=art.GREY, lw=1, dash=None, head=None):
        return self.canvas.line(x, y, xx, yy, _colour(color), lw, dash=dash, head=head)

    def rect(self, x, y, w, h, fill="none", stroke=None, lw=1, rx=0):
        return self.canvas.rect(x, y, w, h, _colour(fill), _colour(stroke), lw, rx=rx)

    def circle(self, x, y, r, fill="none", stroke=None, lw=1):
        # Small activity dots retain size/brightness coding.  Outlines keep
        # inactive/open cells visible when printed without colour.
        mapped_fill, mapped_stroke = _colour(fill), _colour(stroke)
        if r <= 3 and fill not in ("none", "#FFFFFF", "white") and isinstance(fill, str) and fill.startswith("#"):
            luminance = sum(a * b for a, b in zip(_rgb(mapped_fill), (.2126, .7152, .0722)))
            if luminance > 180:
                mapped_stroke = mapped_stroke or GREY
                lw = max(.35, lw if stroke else .35)
        return self.canvas.circle(x, y, r, mapped_fill, mapped_stroke, lw)

    def ellipse(self, x, y, rx, ry, fill="none", stroke=None, lw=1):
        return self.canvas.ellipse(x, y, rx, ry, _colour(fill), _colour(stroke), lw)

    def poly(self, points, fill="none", stroke=art.GREY, lw=1):
        return self.canvas.poly(points, _colour(fill), _colour(stroke), lw)


def angle_ring(c, x, y, index, colour=art.STATE, *, bounded=False, recurrent=True, label=None):
    """Draw the same printed angle-ring glyph in the overview and scaled motifs."""
    scale = 1.0 / c.scales[-1]
    c.add('<g class="angle-ring">')
    c.group(f"translate({x} {y}) scale({scale:.8f})")
    mini_ring(c, 0, 0, ANGLE_RING_RADIUS, index, colour,
              bounded=bounded, recurrent=recurrent, text=label)
    c.end()
    c.add('</g>')


def goal_orientation_rings(c, centers, y, goal_lpy):
    """Draw the goal's lift, pitch and yaw using the circular ring map."""
    mapping = RingMap.circle(RING_N)
    for x, angle, label in zip(centers, goal_lpy, ("α*", "β*", "γ*")):
        angle_ring(c, x, y, mapping.position(angle), art.GOAL, label=label)


@lru_cache(maxsize=1)
def _photograph():
    """Embed the source photograph at its original framing."""
    return base64.b64encode((ASSETS / "tiago_user_cutout.png").read_bytes()).decode("ascii")


def _photo_label(c, x, y, label, **kwargs):
    """Keep live text legible against the photograph in print."""
    c.text(x, y, label, **kwargs)
    c.parts[-1] = c.parts[-1].replace(
        '<text ', '<text stroke="#FFFFFF" stroke-width="2.8" paint-order="stroke" ', 1)


def robot_photo(c):
    c.add('<image id="tiago-photograph" x="49" y="77" width="238.218" height="191" '
          'href="data:image/png;base64,%s"/>' % _photograph())
    # The photograph shows the regions of the selected axes schematically.
    c.add('<g id="tiago-joint-labels" aria-label="Joint-state annotations">')
    for joint, (x, y), (lx, ly), (tx, ty), anchor in (
        ("arm_1_joint", (126, 227), (129, 240), (125, 253), "end"),
        ("arm_4_joint", (82, 192), (109, 179), (113, 183), "start"),
        ("arm_7_joint", (107, 134), (98, 120), (94, 124), "end"),
    ):
        c.line(lx, ly, x, y, "#FFFFFF", 2.8)
        c.line(lx, ly, x, y, art.GREY, 1)
        c.circle(x, y, 5.7, "#FFFFFF", art.STATE, 1.2)
        c.circle(x, y, 1.8, art.STATE)
        _photo_label(c, tx, ty, TIAGO_JOINT_ANGLE_LABELS[joint], size=13,
                     color=INK, anchor=anchor, italic=True)
    c.add('</g>')

    c.add('<g id="tiago-pose-frame" aria-label="End-effector pose frame">')
    origin = (114, 129)
    for dx, dy, axis in ((31, 12, "x"), (-4, -25, "y"), (23, -19, "z")):
        c.line(*origin, origin[0] + dx, origin[1] + dy, "#FFFFFF", 3)
        c.line(*origin, origin[0] + dx, origin[1] + dy, art.GREY, 1, head="grey")
        _photo_label(c, origin[0] + dx + 5, origin[1] + dy + 3, axis,
                     size=10.8, color=INK, anchor="start")
    c.circle(*origin, 3, "#FFFFFF", art.GREY, 1)
    _photo_label(c, 173, 110, "p, R", color=INK, size=13, anchor="middle", italic=True)
    c.add('</g>')
