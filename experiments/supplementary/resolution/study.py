"""The resolution study's files and numbers: ``experiment.yaml``, one result file per (inference settings, DoF), the
reference (the paper's runs), the table, and the choice of the settings Fig. 6c, d draw.

Standard library and PyYAML only (``table``, ``status`` and ``select`` run on the host); the runs themselves go through
``experiments.energy.run.run`` (meter, energy counter, machine checks, resume, progress bar).
"""

from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any, Dict, List, Optional

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RESULTS = os.path.join(REPO, "results", "supplementary", "resolution")
SELECTED = os.path.join(HERE, "selected.yaml")       # read by analysis/fig6.py


def load() -> Dict[str, Any]:
    with open(os.path.join(HERE, "experiment.yaml"), encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def result_path(settings: str, n: int) -> str:
    return os.path.join(RESULTS, settings, "tiago_%d_dof.json" % n)


def reference_path(n: int) -> str:
    return os.path.join(REPO, load()["reference"].format(n=n))


def read(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def summary(document: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A run's numbers: reaching (reached, median final errors) and metrics.run (ms/s, J/s)."""

    from experiments.energy import metrics
    if not document or metrics.problems(document):
        return None
    rows, m = document["rows"], metrics.run(document)
    return {"reaches": len(rows), "reached": sum(bool(r["reached"]) for r in rows), "task": document["design"]["task"],
            "position_pct": statistics.median(100.0 * r["final_error_reach"] for r in rows),
            "orientation_deg": statistics.median(float(r["final_error_deg"]) for r in rows),
            "ms_per_s": m["ms_per_s"], "ms_per_tick": m["ms_per_s"] * float(document["tick_s"]),
            "j_per_s_above": m["j_per_s_above"], "j_per_s_total": m["j_per_s_total"],
            "resources": document["resources"]["label"], "as_set_up": document["resources"]["as_set_up"]}


def rows() -> List[Dict[str, Any]]:
    """Every (configuration, DoF) run done so far, and the reference runs, as ``summary`` rows."""

    plan, out = load(), []
    for n in plan["dofs"]:
        ref = summary(read(reference_path(n)))
        if ref:
            out.append(dict(ref, config="paper", resolution_ms=0.1, dof=n))
        for config in plan["settings"]:
            s = summary(read(result_path(config, n)))
            if s:
                from rak_inference.model import settings as inference_settings
                out.append(dict(s, config=config, resolution_ms=float(inference_settings(config)["resolution_ms"]), dof=n))
    return out


def table_text() -> str:
    lines = ["%-15s %4s %8s %9s %8s %9s %9s %9s %10s" % ("configuration", "DoF", "reached", "pos %", "ori deg", "ms/s",
                                                       "ms/tick", "J/s above", "J/s total")]
    for r in rows():
        lines.append("%-15s %4d %5d/%-2d %9.2f %8.2f %9.1f %9.1f %9.1f %10.1f%s" % (
            r["config"], r["dof"], r["reached"], r["reaches"], r["position_pct"], r["orientation_deg"], r["ms_per_s"],
            r["ms_per_tick"], r["j_per_s_above"], r["j_per_s_total"], "" if r["as_set_up"] else "  (not as set up)"))
    return "\n".join(lines)


def select() -> str:
    """The coarsest configuration whose every DoF reaches as well as the paper's runs (``selection`` of
    experiment.yaml); written to ``selected.yaml`` beside it, which Fig. 6c, d read (analysis/fig6.py)."""

    from rak_inference.model import settings as inference_settings
    plan, table = load(), rows()
    rule = plan["selection"]
    passing = []
    for config in plan["settings"]:
        mine = {r["dof"]: r for r in table if r["config"] == config}
        ref = {r["dof"]: r for r in table if r["config"] == "paper"}
        if set(mine) != set(plan["dofs"]) or any(mine[n]["reaches"] < plan["pairs"] for n in plan["dofs"]):
            continue                                                           # not run on every DoF yet
        if all(mine[n]["reached"] >= ref[n]["reached"] - rule["reached_within"]
               and mine[n]["position_pct"] <= rule["max_median_position_error_pct"] for n in plan["dofs"]):
            passing.append(config)
    if not passing:
        raise SystemExit("no configuration passes (or none is complete): see the table")
    chosen = max(passing, key=lambda c: float(inference_settings(c)["resolution_ms"]))
    with open(SELECTED, "w", encoding="utf-8") as stream:
        stream.write("# written by: python -m experiments.supplementary.resolution select (%s)\n"
                     "# the coarsest NEST step whose every DoF reaches as well as the paper's runs; Fig. 6c, d draws it\n"
                     "selected: %s\npassing: [%s]\n" % (time.strftime("%Y-%m-%d"), chosen, ", ".join(passing)))
    return chosen


def status_text() -> str:
    from benchmark.progress import bar, clock
    plan = load()
    lines = ["Resolution study, TIAGo %d-%d DoF, %d reaches per run" % (plan["dofs"][0], plan["dofs"][-1], plan["pairs"]), ""]
    for config in plan["settings"]:
        for n in plan["dofs"]:
            path, done, age = result_path(config, n), 0, None
            if os.path.exists(path):
                done = len(read(path).get("rows", []))
                age = time.time() - os.path.getmtime(path)
            state = "done" if done >= plan["pairs"] else "waiting" if age is None else "running" if age < 1800 else "stopped"
            detail = "" if age is None or state == "done" else "last reach %s ago" % clock(age)
            lines.append("%-15s tiago_%d_dof %-8s %s %2d/%d  %s" % (config, n, state, bar(done / float(plan["pairs"]), 12),
                                                                  done, plan["pairs"], detail))
    return "\n".join(lines)
