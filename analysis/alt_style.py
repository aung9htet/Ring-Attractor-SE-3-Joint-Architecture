"""The look shared by the alternate figures (Figs. 1-3 alt): typeface, sizes, panel headings and colours.

Colours, line styles and markers of the six models are those of Fig. 1 (alt) a's hand paths
(``architecture/figure1_alt_paths.py``), so a model looks the same in every figure; ink, state, goal and grey are those of
its circuit. The SVG keeps its text as text (Liberation Sans, else Arial); ``python3 -B -m analysis alt_pdf`` prints it to
PDF and PNG on the host with Chrome, as for Fig. 1, so the figures share one typeface.
"""
from __future__ import annotations

import functools
import logging
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import _afm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from .architecture.figure1_alt_paths import COLOURS, CONTROLLERS, MARKERS, STYLES  # noqa: E402
from .architecture.print_pdf import print_svg  # noqa: E402
from .common import FIGURES  # noqa: E402

INK, STATE, GOAL, GREY, PALE = "#202124", "#2C656B", "#91651E", "#59636A", "#AAB2B7"
GOAL_FILL = "#F6EFE2"                     # a light wash of GOAL: the tolerance region
#: per model, as in Fig. 1 (alt) a: name, colour, line style, marker (RAK's paths carry no marker; a point gets a circle)
MODEL = {key: (name, colour, style, marker or "o")
         for (key, name, *_), colour, style, marker in zip(CONTROLLERS, COLOURS, STYLES, MARKERS)}
LETTER_PT, TITLE_PT, LABEL_PT, TICK_PT, NOTE_PT = 8.6, 7.7, 6.3, 5.6, 5.4


#: the error-against-time axes of Figs. 3 and 4 (alt), the same in both: label, log limits and ticks. Every reach starts
#: about 255 mm and 55 degrees away; what the panels compare is where the error settles, 10-100 times lower.
ERROR_AXES = (("Position error (mm)", (1, 300), (1, 3, 10, 30, 100, 300)),
              ("Orientation error (°)", (.1, 100), (.1, .3, 1, 3, 10, 30, 100)))


def error_axis(ax, which, tolerance):
    """Log y axis ``which`` (0 position, 1 orientation) of ERROR_AXES, plain tick labels, the tolerance as a band."""

    label, limits, ticks = ERROR_AXES[which]
    ax.set_yscale("log")
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.set_yticklabels(["%g" % t for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel(label)
    ax.axhspan(limits[0], tolerance, color=GOAL_FILL, lw=0, zorder=0)
    ax.axhline(tolerance, color=GOAL, lw=.7, ls=(0, (3, 1.3)), zorder=1)


def style(salt):
    """Matplotlib settings for one alternate figure (``salt`` fixes its SVG ids)."""

    return {
        "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": LABEL_PT, "text.color": INK,
        "axes.labelsize": LABEL_PT, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .6,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.2,
        "ytick.major.size": 2.2, "xtick.minor.width": .45, "ytick.minor.width": .45, "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.5,
        "legend.fontsize": TICK_PT, "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": .5,
        "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": salt,
    }


@functools.lru_cache(maxsize=2)
def _helvetica(bold):
    with open(os.path.join(matplotlib.get_data_path(), "fonts", "afm", "phvb8a.afm" if bold else "phvr8a.afm"), "rb") as f:
        return _afm.AFM(f)


def text_mm(value, size_pt, bold=False):
    """Width of ``value`` as Chrome draws it (Liberation Sans has Helvetica's widths). Matplotlib in the model image
    measures text in DejaVu Sans, which is wider, so a row of labels laid out by it comes out unevenly spaced."""

    font = _helvetica(bold)
    units = 0
    for character in value:
        try:
            units += font.get_width_char(character)
        except KeyError:                     # outside Helvetica's table (e.g. "≤"): an average width
            units += 556
    return units / 1000 * size_pt * 25.4 / 72


class Page:
    """A figure laid out in millimetres from its top-left corner."""

    def __init__(self, width_mm, height_mm):
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # the typeface is Chrome's, not Matplotlib's
        self.width, self.height = width_mm, height_mm
        self.fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")

    def rect(self, x, y, w, h):
        return [x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height]

    def axes(self, x, y, w, h, **kwargs):
        """Axes ``w`` x ``h`` mm, its top-left corner ``x`` mm from the left and ``y`` mm from the top."""

        return self.fig.add_axes(self.rect(x, y, w, h), **kwargs)

    def text(self, x, y, value, **kwargs):
        return self.fig.text(x / self.width, 1 - y / self.height, value, **kwargs)

    def heading(self, x, y, letter, title):
        """Fig. 1 (alt)'s panel heading, bold letter and bold title; (``x``, ``y``) is the letter's baseline."""

        self.text(x, y, letter, fontsize=LETTER_PT, fontweight="bold", va="baseline")
        self.text(x + 4.2, y, title, fontsize=TITLE_PT, fontweight="bold", va="baseline")

    def key_row(self, y, entries, size=TICK_PT, handle=5.0, pad=1.2, gap=4.5, span=None):
        """One row of key entries centred across the page (or across ``span``, (left, right) in mm), ``y`` mm from the
        top. Each entry is (Line2D or Rectangle properties, label); a dict with "fc" draws a box, otherwise a line with
        its marker."""

        left, right = span or (0, self.width)
        widths = [handle + pad + text_mm(label, size) for _, label in entries]
        x = left + (right - left - sum(widths) - gap * (len(entries) - 1)) / 2
        ax = self.axes(0, y - 2, self.width, 4)
        ax.set(xlim=(0, self.width), ylim=(-2, 2))
        ax.axis("off")
        for (props, label), width in zip(entries, widths):
            if "fc" in props:
                ax.add_patch(Rectangle((x + .4, -1.1), handle - .8, 2.2, **props))
            else:
                props = dict(props)
                marker = {k: props.pop(k) for k in ("marker", "ms", "mfc", "mec", "mew") if k in props}
                ax.add_line(Line2D([x, x + handle], [0, 0], **props))
                if marker:
                    ax.add_line(Line2D([x + handle / 2], [0], ls="none", **marker,
                                       color=props.get("color")))
            ax.text(x + handle + pad, 0, label, fontsize=size, va="center", ha="left")
            x += width + gap

    def save(self, name):
        """The SVG, then its PDF and PNG where Chrome and Poppler exist (on the host)."""

        svg = FIGURES / (name + ".svg")
        self.fig.savefig(svg, dpi=600, facecolor="white", metadata={"Date": None})
        plt.close(self.fig)
        if print_svg(svg, self.width, self.height, name):
            print("wrote analysis/figures/%s.{svg,pdf,png}" % name)
        else:
            print("wrote analysis/figures/%s.svg; print it to PDF and PNG on the host (Chrome and Poppler): "
                  "python3 -B -m analysis alt_pdf" % name)
