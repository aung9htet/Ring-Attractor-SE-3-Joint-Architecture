"""Turn the architecture SVGs into PDF and PNG (needs Chrome or Chromium, and Poppler's pdftoppm).

The SVGs are the figures; this only prints them to vector PDF at their journal size. Run on the host if the image has
no browser.
"""
import re

from ..common import FIGURES
from .print_pdf import print_svg

SIZES = ["fig1_model"]   # 178 mm wide; the height is read from the SVG


def main():
    for name in SIZES:
        svg = FIGURES / (name + ".svg")
        height = float(re.search(r'height="([0-9.]+)mm"', svg.read_text()).group(1))
        if not print_svg(svg, 178, height, name, png=("-scale-to", "2200")):
            raise SystemExit("Chrome or Chromium, and Poppler's pdftoppm, are needed to print the architecture SVGs "
                             "to PDF (the SVGs are already written).")
    print("architecture PDFs and PNGs written to analysis/figures/")


if __name__ == "__main__":
    main()
