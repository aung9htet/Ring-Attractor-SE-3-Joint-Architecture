"""One run: a controller on ``tiago{n}`` (kinematic arm), the first ``pairs`` of the arm's test pairs, every reach
metered tick by tick (latency, CPU package energy). The package's idle power is measured before the run.

``results/<controller>_tiago{n}[_<device>].json``, written after every reach; running again goes on where it stopped.
Each file says what resources it was measured on (``"resources"``, from ``machine.resources``), and
``results/resources.json`` lists them for the whole folder. A run refuses to start on a machine that is not as
``machine.env`` sets it up (``any_resources`` overrides, and the file then says so), and never adds reaches to a file
measured on other resources.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from .controllers import HERE, make_loop
from .machine import load, resources, same_set_up

RESULTS = os.path.join(HERE, "results")
KEEP = ("reached", "final_error_deg", "final_error_reach", "duration_s")


def run_path(controller: str, n: int, device: str = "cpu") -> str:
    return os.path.join(RESULTS, "%s_tiago%d%s.json" % (controller, n, "" if device == "cpu" else "_" + device))


def read(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def write(path: str, document: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(document, stream)
    os.replace(path + ".tmp", path)


def manifest(folder: str = RESULTS) -> None:
    """``<folder>/resources.json``: for each set-up of resources, its description and the files measured with it."""

    sets: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or name == "resources.json":
            continue
        res = read(os.path.join(folder, name)).get("resources")
        if not res:
            continue
        entry = next((e for e in sets if same_set_up(e["resources"], res)), None)
        if entry is None:
            entry = {"label": res["label"], "resources": {k: res[k] for k in ("device", "hardware", "set_up")}, "files": []}
            sets.append(entry)
        entry["files"].append({"file": name, "as_set_up": res["as_set_up"], "differences": res["differences"]})
    write(os.path.join(folder, "resources.json"), {
        "what": "the resources each result file of this folder was measured on (rak_energy_efficiency_benchmark/machine.env)",
        "set_ups": sets})


def run(controller: str, n: int, pairs: int = 30, threads: int = 8, device: str = "cpu", idle_s: float = 10.0,
        max_minutes: Optional[float] = None, any_resources: bool = False, idle_around_s: float = 2.0,
        reach_s: float = 25.0, even_idle_bins: bool = False, config: Optional[str] = None,
        results_dir: Optional[str] = None) -> str:
    """Every reach: placed; ``idle_around_s`` of idle recorded; ``reach_s`` of reach time, metered tick by tick,
    never stopping early (so every trace is the same length); ``idle_around_s`` of idle recorded again.
    ``even_idle_bins``: the idle recordings in even bins that take ``idle_around_s`` (power.idle_trace); the file
    then says ``"idle_bins": "even"``. ``config``: the RAK model's inference configuration (controllers.make_loop); a
    configuration on the fast image is measured on machine.env's fast set-up (FAST_CPUS). ``results_dir``: write
    ``<results_dir>/tiago_<n>_dof.json`` instead of ``results/<controller>_tiago<n>.json``."""

    from reaching_benchmark.benchmark import test_pairs, tick_progress
    from reaching_benchmark.closed_loop import trial_row
    from reaching_benchmark.progress import Progress, say

    from .meter import Meter
    from .power import Rapl, idle_power, idle_trace

    started = time.time()
    rapl = Rapl()                                          # fails early, with the fix, if the counter is unreadable
    inference = None
    if config is not None:
        from ring_attractor_kinematics.configuration import load_inference
        inference = load_inference(config)
    used = resources(threads, device, "fast" if inference is not None and inference.image == "fast" else "default")
    if not used["as_set_up"]:
        problem = "not as machine.env sets it up: %s" % "; ".join(used["differences"])
        if not any_resources:
            raise RuntimeError(problem + " (prepare the host and start through run_all.bash, or pass --any-resources)")
        say("warning: " + problem + "; the result file records it")
    path = run_path(controller, n, device) if results_dir is None else os.path.join(results_dir, "tiago_%d_dof.json" % n)
    earlier = read(path)
    if earlier.get("rows") and not same_set_up(earlier.get("resources", {}), used):
        raise RuntimeError("%s was measured on other resources (%s); move it away to measure again"
                           % (path, earlier.get("resources", {}).get("label", "not recorded")))
    rows: List[Dict[str, Any]] = list(earlier.get("rows", []))
    done = {r["index"] for r in rows}
    loop, described = make_loop(controller, n, threads, device, config)
    if abs(loop.design.trial_s - reach_s) > 1e-9:                  # the loop runs design.trial_s of reach time
        import dataclasses
        loop.design = dataclasses.replace(loop.design, trial_s=float(reach_s))
    chosen = [p for p in test_pairs(loop.chain, pairs) if p.index not in done]
    label = "%s tiago%d" % (controller, n)
    if not chosen:
        say("%s: all %d reaches done" % (label, len(rows)))
        return path
    say("%s: idle power over %g s ..." % (label, idle_s))
    idle_w = idle_power(rapl, idle_s)
    say("%s: idle %.1f W" % (label, idle_w))
    meter = Meter(loop, rapl)
    loop.warm_up()
    progress = Progress(label, pairs, len(rows), earlier.get("wall_s", 0.0), sum(bool(r["reached"]) for r in rows))
    for pair in chosen:
        if max_minutes is not None and (time.time() - started) / 60.0 > max_minutes:
            break
        loop.place(pair.start)
        progress.start("%d" % pair.index)
        before = idle_trace(rapl, idle_around_s, loop.dt, even_idle_bins)
        meter.start()
        trial = loop.reach(pair.goal, pair.goal_position, stop_when_settled=False,
                           on_tick=tick_progress(progress, loop, pair))
        latency, energy = meter.stop()
        after = idle_trace(rapl, idle_around_s, loop.dt, even_idle_bins)
        full = trial_row(trial, loop.design)
        row = {k: full[k] for k in KEEP if k in full}
        row.update(index=pair.index, idle_w=idle_w, loadavg=load(), latency_s=latency, energy_j=energy,
                   idle_before_w=before, idle_after_w=after)
        rows.append(row)
        rows.sort(key=lambda r: r["index"])
        progress.finish(bool(row["reached"]), "%s pair %d: %d ticks, median latency %.3g s, %.3g J (package) | %d done" % (
            label, pair.index, len(latency), sorted(latency)[len(latency) // 2], sum(energy), len(rows)))
        write(path, {"controller": controller, "arm": "tiago%d" % n, "plant": "light", "device": device, "tick_s": loop.dt,
                     "design": loop.design.describe(), "resources": used, "described": described, "planned": pairs,
                     "reach_s": reach_s, "stops_early": False, "idle_around_s": idle_around_s, "rows": rows,
                     "wall_s": earlier.get("wall_s", 0.0) + time.time() - started,
                     **({"idle_bins": "even"} if even_idle_bins else {}),
                     **({"config": config} if config is not None else {})})
        manifest(os.path.dirname(path))
    progress.close()
    return path
