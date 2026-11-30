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
    """The coarsest configuration whose every DoF reaches as well as the study's finest step (``selection`` of
    experiment.yaml); written to ``selected.yaml`` beside it, which Fig. 6c, d read (analysis/fig6.py)."""

    from rak_inference.model import settings as inference_settings
    plan, table = load(), rows()
    rule = plan["selection"]
    passing = []
    for config in plan["settings"]:
        mine = {r["dof"]: r for r in table if r["config"] == config}
        ref = {r["dof"]: r for r in table if r["config"] == rule["against"]}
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
                     "# the coarsest NEST step whose every DoF reaches as well as %s; Fig. 6c, d draws it\n"
                     "selected: %s\npassing: [%s]\n" % (time.strftime("%Y-%m-%d"), rule["against"], chosen, ", ".join(passing)))
    return chosen


RUN_OVERHEAD_S = 40.0      # per run: the container, the network loaded, the idle power measured


def _per_reach_s(path: str) -> Optional[float]:
    data = read(path)
    rows = data.get("rows", [])
    return float(data["wall_s"]) / len(rows) if rows and data.get("wall_s") else None


def status_text() -> str:
    """The summary (the run going now; per step: runs and reaches done and left, reached, time left) and one line per
    run. Time left: a run's own pace once it has reaches; otherwise the same step's pace on fewer DoF, scaled by DoF as
    the paper's runs (``reference``) took longer per reach."""

    from benchmark.progress import bar, clock
    plan = load()
    pairs, dofs = int(plan["pairs"]), list(plan["dofs"])
    reference = {n: _per_reach_s(reference_path(n)) for n in dofs}
    runs, now = [], None
    for config in plan["settings"]:
        for n in dofs:
            path = result_path(config, n)
            rows = read(path).get("rows", []) if os.path.exists(path) else []
            age = time.time() - os.path.getmtime(path) if os.path.exists(path) else None
            done = len(rows)
            state = "done" if done >= pairs else "waiting" if age is None else "running" if age < 1800 else "stopped"
            run = {"config": config, "n": n, "done": done, "reached": sum(1 for r in rows if r.get("reached")),
                   "state": state, "age": age, "pace": _per_reach_s(path)}
            runs.append(run)
            if state == "running":
                now = run
    for run in runs:                                   # a pace for every run not started, from its step's runs so far
        if run["pace"] is None:
            known = [r for r in runs if r["config"] == run["config"] and r["pace"] and reference.get(r["n"])]
            if known and reference.get(run["n"]):
                base = max(known, key=lambda r: r["n"])
                run["pace"] = base["pace"] * reference[run["n"]] / reference[base["n"]]
    left_s = lambda r: (pairs - r["done"]) * (r["pace"] or 0.0) + (RUN_OVERHEAD_S if r["state"] == "waiting" else 0.0)

    total_runs, total_reaches = len(runs), len(runs) * pairs
    runs_done = sum(1 for r in runs if r["state"] == "done")
    reaches_done = sum(min(r["done"], pairs) for r in runs)
    lines = ["Resolution study: TIAGo %d-%d DoF at %d NEST steps, %d reaches per run (%d runs, %d reaches)"
             % (dofs[0], dofs[-1], len(plan["settings"]), pairs, total_runs, total_reaches), ""]
    if now is not None:
        lines.append("Now:      %s tiago_%d_dof, reach %d/%d, last reach %s ago, this run about %s left"
                     % (now["config"], now["n"], now["done"], pairs, clock(now["age"]), clock(left_s(now))))
    elif runs_done == total_runs:
        lines.append("Now:      every run done")
    else:
        lines.append("Now:      nothing running (%d runs left: experiments/supplementary/resolution/run.bash resumes)"
                     % (total_runs - runs_done))
    stopped = [r for r in runs if r["state"] == "stopped"]
    if stopped:
        lines.append("Stopped:  %s (no reach for 30 min; see logs/run.log)"
                     % ", ".join("%s tiago_%d_dof" % (r["config"], r["n"]) for r in stopped))
    lines.append("Overall:  %s %d/%d runs, %d/%d reaches, about %s left (estimate)"
                 % (bar(reaches_done / float(total_reaches), 24), runs_done, total_runs, reaches_done, total_reaches,
                    clock(sum(left_s(r) for r in runs))))
    lines += ["", "%-15s %-10s %-10s %-14s %-16s %s" % ("step", "runs done", "runs left", "reaches done", "reached target",
                                                       "time left")]
    for config in plan["settings"]:
        mine = [r for r in runs if r["config"] == config]
        d = sum(1 for r in mine if r["state"] == "done")
        reaches = sum(min(r["done"], pairs) for r in mine)
        reached = sum(r["reached"] for r in mine)
        lines.append("%-15s %-10s %-10d %-14s %-16s %s" % (config, "%d/%d" % (d, len(mine)), len(mine) - d,
                                                           "%d/%d" % (reaches, len(mine) * pairs),
                                                           "%d/%d" % (reached, reaches) if reaches else "-",
                                                           "done" if d == len(mine) else "about " + clock(sum(left_s(r) for r in mine))))
    lines += ["", "Each run (runs in this order):"]
    for r in runs:
        detail = "" if r["age"] is None or r["state"] == "done" else "last reach %s ago" % clock(r["age"])
        reached = "reached %2d" % r["reached"] if r["done"] else "          "
        lines.append("%-15s tiago_%d_dof %-8s %s %2d/%d  %s  %s" % (r["config"], r["n"], r["state"],
                                                                 bar(r["done"] / float(pairs), 12), r["done"], pairs,
                                                                 reached, detail))
    return "\n".join(lines)
