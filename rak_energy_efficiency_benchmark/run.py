"""One run: a controller on ``tiago{n}`` (kinematic arm), the first ``pairs`` of the arm's test pairs, every reach
metered tick by tick (latency, CPU package energy). The package's idle power is measured before the run.

``results/<controller>_tiago{n}[_<device>].json``, written after every reach; running again goes on where it stopped.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from .controllers import HERE, make_loop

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


def run(controller: str, n: int, pairs: int = 5, threads: int = 8, device: str = "cpu", idle_s: float = 10.0,
        max_minutes: Optional[float] = None) -> str:
    from reaching_benchmark.benchmark import test_pairs, tick_progress
    from reaching_benchmark.closed_loop import trial_row
    from reaching_benchmark.progress import Progress, say

    from .machine import load, state
    from .meter import Meter
    from .power import Rapl, idle_power

    started = time.time()
    rapl = Rapl()                                          # fails early, with the fix, if the counter is unreadable
    machine = state()
    if len(machine["cpus"]) < threads:
        say("warning: %d threads on %d CPUs %s" % (threads, len(machine["cpus"]), machine["cpus"]))
    path = run_path(controller, n, device)
    earlier = read(path)
    rows: List[Dict[str, Any]] = list(earlier.get("rows", []))
    done = {r["index"] for r in rows}
    loop, described = make_loop(controller, n, threads, device)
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
        meter.start()
        trial = loop.reach(pair.goal, pair.goal_position, on_tick=tick_progress(progress, loop, pair))
        latency, energy = meter.stop()
        full = trial_row(trial, loop.design)
        row = {k: full[k] for k in KEEP if k in full}
        row.update(index=pair.index, idle_w=idle_w, loadavg=load(), latency_s=latency, energy_j=energy)
        rows.append(row)
        rows.sort(key=lambda r: r["index"])
        progress.finish(bool(row["reached"]), "%s pair %d: %d ticks, median latency %.3g s, %.3g J (package) | %d done" % (
            label, pair.index, len(latency), sorted(latency)[len(latency) // 2], sum(energy), len(rows)))
        write(path, {"controller": controller, "arm": "tiago%d" % n, "plant": "light", "device": device, "tick_s": loop.dt,
                     "design": loop.design.describe(), "described": described, "machine": machine, "planned": pairs, "rows": rows,
                     "wall_s": earlier.get("wall_s", 0.0) + time.time() - started})
    progress.close()
    return path
