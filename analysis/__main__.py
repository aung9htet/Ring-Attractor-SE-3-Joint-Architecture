"""``python3 -m analysis COMMAND``: the paper's figures from the runs in ``results/``.

  derive                 shared data for several figures (NumPy only; seconds)
  activity               the spikes of Fig. 2a-c: a forward replay in NEST (seconds)
  figure NAME [NAME..]   one or more figures by name (``list`` shows them), or ``all``
  architecture           Fig. 1: the hand paths (figure fig1) beside the circuit and motifs (SVG, then PDF with Chrome)
  architecture_alt       Fig. 1 (fig1_model_alt): its SVG, and its PDF and PNG where Chrome and Poppler exist
  architecture_alt_pdf   on the host (Chrome, Poppler; no NumPy needed): print Fig. 1's SVG to PDF and PNG
  alt_pdf                on the host, the same for every alternate figure drawn (Figs. 1-6 alt, Supp. Figs. S1-S3)
  all                    derive, activity, every figure, the earlier Fig. 1 and Fig. 1's SVG, in that order
  list                   every figure: its name, output file and what it needs first

Run inside the model image, e.g. ``docker/run.bash nest -- 'python3 -B -m analysis all'``, then
``python3 -B -m analysis architecture_alt_pdf`` on the host for Fig. 1's PDF. Outputs go to
``analysis/figures/`` and ``analysis/source_data/`` (see analysis/README.md).
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Tuple

#: diagnostic supplementary figures: name -> (module, output file, needs)
DIAGNOSTICS: Dict[str, Tuple[str, str, str]] = {
    "supp_forward": ("fig2_forward", "supp_forward", "-"),
    "supp_observer": ("fig3_estimation", "supp_observer", "-"),
    "supp_observer_pole": ("extended_observer", "supp_observer_pole", "-"),
    "supp_screening": ("extended_screening", "supp_screening", "-"),
}
#: figures with a module of their own in analysis/: name -> (module, output file, needs)
MODULES: Dict[str, Tuple[str, str, str]] = {
    "fig6": ("fig6", "fig6_robots", "-"),
    "supp_resolution": ("supp_resolution", "supp_resolution", "the resolution study (experiments/supplementary/resolution/)"),
    "fig2_alt": ("fig2_alt", "fig2_representation_alt", "derive, activity; then alt_pdf on the host for its PDF"),
    "fig3_alt": ("fig3_alt", "fig3_reaching_alt", "-; then alt_pdf on the host for its PDF"),
    "fig4_alt": ("fig4_alt", "fig4_joint_loss_alt", "derive; then alt_pdf on the host for its PDF"),
    "fig5_alt": ("fig5_alt", "fig5_robots_alt", "-; then alt_pdf on the host for its PDF"),
    "fig6_alt": ("fig6_alt", "fig6_workspace_alt", "as fig7; then alt_pdf on the host for its PDF"),
    "figS1": ("figS1", "figS1_reaching", "-; then alt_pdf on the host for its PDF"),
    "figS2": ("figS2", "figS2_failure", "derive; then alt_pdf on the host for its PDF"),
    "figS3": ("figS3", "figS3_nest_step", "the resolution study (experiments/supplementary/resolution/); then alt_pdf"),
    "fig7": ("fig7", "fig7_workspace", "reach_workspace; the TIAGo render (python -m analysis.workspace scene, render)"),
}


def figure_table() -> List[Tuple[str, str, str]]:
    from .figures import FIGURE_MAKERS

    rows = [(name, output, needs) for name, (_, output, needs) in FIGURE_MAKERS.items()]
    rows += [(name, output, needs) for name, (_, output, needs) in DIAGNOSTICS.items()]
    rows += [(name, output, needs) for name, (_, output, needs) in MODULES.items()]
    return rows


def run_figures(names: List[str]) -> None:
    import importlib

    import matplotlib.pyplot as plt

    from . import figures

    known = set(figures.FIGURE_MAKERS) | set(DIAGNOSTICS) | set(MODULES)
    if names == ["all"]:
        names = list(figures.FIGURE_MAKERS) + list(DIAGNOSTICS) + list(MODULES)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit("unknown figure(s): %s; python3 -m analysis list shows them" % ", ".join(unknown))
    for name in names:
        print("figure", name, flush=True)
        with plt.rc_context():                 # a figure's style never reaches the next one
            if name in figures.FIGURE_MAKERS:
                figures.FIGURE_MAKERS[name][0]()
            elif name in MODULES:
                importlib.import_module("." + MODULES[name][0], __package__).draw()
            else:
                importlib.import_module(".diagnostics." + DIAGNOSTICS[name][0], __package__).draw()
    figures.finish()
    print("figures written to analysis/figures/, panel data to analysis/source_data/plotexports/")


def architecture() -> None:
    from .architecture import draw_figure1_b_final, render_figure1_b_final

    draw_figure1_b_final.make()
    try:
        render_figure1_b_final.main()
    except SystemExit as stop:
        print(stop)


#: the alternate figures, printed from their SVGs by alt_pdf (on the host)
ALT = ("fig1_model_alt", "fig2_representation_alt", "fig3_reaching_alt", "fig4_joint_loss_alt", "fig5_robots_alt",
       "fig6_workspace_alt", "figS1_reaching", "figS2_failure", "figS3_nest_step")


def print_alt() -> None:
    import re

    from .architecture.print_pdf import print_svg
    from .common import FIGURES

    to_mm = {"mm": 1, "pt": 25.4 / 72}
    for name in ALT:
        svg = FIGURES / (name + ".svg")
        if not svg.exists():
            print("%s.svg not drawn yet; skipped" % name)
            continue
        head = svg.read_text(encoding="utf-8")[:2000]
        width, height = (float(v) * to_mm[u] for key in ("width", "height")
                         for v, u in [re.search(r'<svg[^>]*?\b%s="([0-9.]+)(mm|pt)"' % key, head, re.S).groups()])
        if not print_svg(svg, round(width, 2), round(height, 2), name):
            raise SystemExit("needs Chrome or Chromium and Poppler (pdftoppm)")
        print("wrote %s.{pdf,png} from %s.svg" % (name, name))


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("derive", "activity", "figure", "architecture", "architecture_alt",
                                                   "architecture_alt_pdf", "alt_pdf", "all", "list"))
    parser.add_argument("names", nargs="*", help="figure names for 'figure' (or 'all')")
    args = parser.parse_args(argv)
    if args.command == "list":
        print("%-24s %-28s %s" % ("name", "output (analysis/figures/)", "run first"))
        for name, output, needs in figure_table():
            print("%-24s %-28s %s" % (name, output + ".pdf", needs))
        return 0
    if args.command == "derive":
        from . import derive
        derive.main()
    elif args.command == "activity":
        from . import activity
        activity.main()
    elif args.command == "figure":
        if not args.names:
            parser.error("name one or more figures, or 'all'")
        run_figures(args.names)
    elif args.command == "architecture":
        architecture()
    elif args.command == "architecture_alt":
        from .architecture.draw_figure1_model_alt import draw
        draw()
    elif args.command == "architecture_alt_pdf":
        from .architecture.print_pdf import print_svg
        from .common import FIGURES
        if not print_svg(FIGURES / "fig1_model_alt.svg", 178, 170, "fig1_model_alt"):
            raise SystemExit("needs Chrome or Chromium and Poppler (pdftoppm)")
        print("Wrote fig1_model_alt.{pdf,png} from fig1_model_alt.svg")
    elif args.command == "alt_pdf":
        print_alt()
    elif args.command == "all":
        from . import activity, derive
        derive.main()
        activity.main()
        run_figures(["all"])
        architecture()
        from .architecture.draw_figure1_model_alt import draw
        draw()
    return 0


if __name__ == "__main__":
    sys.exit(main())
