"""Print a figure's SVG to PDF (Chrome or Chromium, headless) and PNG (Poppler, 600 dpi).

Standard library only, so it runs on the host, where Chrome is, while the SVG is drawn in the model image:
``python3 -B -m analysis architecture_alt_pdf``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def tools():
    """Chrome (or Chromium) and Poppler's pdftoppm, or None for each one missing."""

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    return chrome, shutil.which("pdftoppm")


def print_svg(svg_path: Path, width_mm: float, height_mm: float, title: str, png=("-r", "600")) -> bool:
    """Write ``svg_path`` as .pdf and .png beside it; False (nothing written) when Chrome or Poppler is missing.

    ``png`` is pdftoppm's size option: 600 dpi, or e.g. ``("-scale-to", "2200")`` pixels on the long side.
    """

    chrome, poppler = tools()
    if not chrome or not poppler:
        return False
    svg_path = Path(svg_path)
    html = ('<!doctype html><html><head><meta charset="utf-8"><title>%s</title>'
            '<style>@page{size:%gmm %gmm;margin:0}html,body{margin:0;padding:0;'
            'width:%gmm;height:%gmm}svg{display:block}</style></head><body>' % (title, width_mm, height_mm, width_mm, height_mm)
            + svg_path.read_text(encoding="utf-8") + '</body></html>')
    with tempfile.TemporaryDirectory(prefix="rak_figure_") as folder:
        page = Path(folder) / "figure.html"
        page.write_text(html, encoding="utf-8")
        profile = Path(folder) / "chrome"
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu",
                        "--disable-dev-shm-usage", "--user-data-dir=" + str(profile),
                        "--no-pdf-header-footer", "--print-to-pdf=" + str(svg_path.with_suffix(".pdf")),
                        page.as_uri()], check=True, capture_output=True, text=True, timeout=45)
    pdf = svg_path.with_suffix(".pdf")          # Chrome stamps the print time; a fixed one (same length) keeps a redraw the same file
    pdf.write_bytes(re.sub(rb"/(CreationDate|ModDate) \(D:\d{14}", lambda m: m.group(0)[:-14] + b"20000101000000", pdf.read_bytes()))
    subprocess.run([poppler, *png, "-png", "-singlefile", str(svg_path.with_suffix(".pdf")),
                    str(svg_path.with_suffix(""))], check=True, capture_output=True)
    return True
