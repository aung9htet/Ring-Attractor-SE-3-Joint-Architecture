"""The study's tune step, before any run (``python -m experiments.supplementary.resolution tune``), in the fast image on
the pinned machine:

1. **Exactness.** At the export's step (0.1 ms), ``ExportedNetwork`` and ``ImprovedNetwork`` get the same inputs
   (``feed``: test pair 0's start goal, then its goal, while every joint swings 0.2 rad, so every input ring's rates
   change every tick) for ``ticks`` ticks, each in a
   process of its own; their output spike counts must be equal on every tick, or the study stops (exit 2).
2. **Threads and OpenMP.** ``ImprovedNetwork`` at ``settings_resolution_ms`` with each thread count and each OpenMP
   waiting setting (OpenMP reads them when NEST loads, so one process each): ms and J per tick. The one with the least
   energy per tick is kept, unless its latency is more than 5% above the quickest one's; every configuration of the
   study then runs with it (``tune/settings.env``; every number in ``tune/tiago_<n>_dof.json``).

``measure`` is one such process: it prints one JSON line.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .study import HERE, REPO, load

OMP_VARIANTS = [("default", {}), ("passive", {"OMP_WAIT_POLICY": "passive"}),
                ("passive_bound", {"OMP_WAIT_POLICY": "passive", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})]
OMP_KEYS = ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")
LATENCY_SLACK = 1.05
TUNE = os.path.join(HERE, "tune")
SETTINGS = os.path.join(TUNE, "settings.env")


def measure(kind: str, n: int, threads: int, ticks: int, resolution_ms: float) -> Dict[str, Any]:
    """One network in this process: every tick's output counts, latency and package energy; the idle power before."""

    from rak_energy_efficiency_benchmark.power import Rapl, idle_power
    from rak_tiago_inference.network import ExportedNetwork
    from rak_tiago_inference.network_improved import ImprovedNetwork

    rapl = Rapl()
    folder = os.path.join(REPO, "rak_tiago_inference", "configs", "tiago%d" % n)
    t0 = time.perf_counter()
    if kind == "exported":
        if abs(resolution_ms - 0.1) > 1e-12:
            raise ValueError("the exported network runs at the export's step, 0.1 ms")
        net: Any = ExportedNetwork(folder, threads)
    else:
        net = ImprovedNetwork(folder, threads, resolution_ms)
    build_s = time.perf_counter() - t0
    idle_w = idle_power(rapl, 3.0)
    latency, energy, counts = [], [], []
    for q, lpy, p in feed(n, ticks):
        e0, s0 = rapl.read(), time.perf_counter()
        net.encode(q, lpy, p)
        net.step()
        c = net.counts()
        net.decode(c)
        s1, e1 = time.perf_counter(), rapl.read()
        latency.append(s1 - s0)
        energy.append(rapl.joules(e0, e1))
        counts.append(c.astype(int).tolist())
    lat, en = np.array(latency), np.array(energy)
    return {"kind": kind, "dof": n, "threads": threads, "ticks": ticks, "resolution_ms": resolution_ms,
            "build_s": build_s, "idle_w": idle_w, "omp": {k: os.environ.get(k, "") for k in OMP_KEYS},
            "ms_per_tick": 1e3 * float(np.median(lat)), "j_per_tick": float(np.median(en)),
            "j_per_tick_above": float(np.median(en - idle_w * lat)), "counts": counts}


def feed(n: int, ticks: int) -> List[Any]:
    """Test pair 0: its start as the goal for 20 ticks, then its goal; the joints swing 0.2 rad (0.6 s period)
    around the start all along, so every joint ring's input rates change on every tick."""

    from rak_tiago_inference.check import inputs
    held = inputs(n)
    held += [held[-1]] * max(0, ticks - len(held))
    return [(np.asarray(q, dtype=float) + 0.2 * np.sin(2 * np.pi * t * 0.05 / 0.6), lpy, p)
            for t, (q, lpy, p) in enumerate(held[:ticks])]


def _run(kind: str, n: int, threads: int, ticks: int, resolution_ms: float, env: Dict[str, str]) -> Dict[str, Any]:
    full = {k: v for k, v in os.environ.items() if k not in OMP_KEYS}
    full.update(env)
    out = subprocess.run([sys.executable, "-B", "-m", "experiments.supplementary.resolution", "measure", "--network", kind,
                          "--dof", str(n), "--threads", str(threads), "--ticks", str(ticks), "--resolution", str(resolution_ms)],
                         env=full, cwd=REPO, check=True, stdout=subprocess.PIPE, universal_newlines=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _line(name: str, m: Dict[str, Any], extra: str = "") -> str:
    return "%-24s %4.1f ms step %3d threads  build %5.0f s  %8.1f ms/tick  %7.3f J/tick  %7.3f J/tick above idle  %s" % (
        name, m["resolution_ms"], m["threads"], m["build_s"], m["ms_per_tick"], m["j_per_tick"], m["j_per_tick_above"], extra)


def _first_difference(a: List[Any], b: List[Any]) -> Optional[int]:
    return next((t for t, (x, y) in enumerate(zip(a, b)) if x != y), None)


def tune() -> int:
    plan = load()["tune"]
    n, ticks = int(plan["dof"]), int(plan["ticks"])
    os.makedirs(TUNE, exist_ok=True)
    record: Dict[str, Any] = {"dof": n, "ticks": ticks}

    _say("tune 1/2: exactness at 0.1 ms, TIAGo %d DoF, %d ticks" % (n, ticks))
    reference = _run("exported", n, 8, ticks, 0.1, {})
    candidate = _run("improved", n, 8, ticks, 0.1, {})
    first = _first_difference(reference["counts"], candidate["counts"])
    _say(_line("exported", reference))
    _say(_line("improved", candidate, "the same spikes" if first is None else "SPIKES DIFFER from tick %d" % first))
    record["exactness"] = {"same_spikes": first is None, "first_difference": first,
                           "exported": {k: v for k, v in reference.items() if k != "counts"},
                           "improved": {k: v for k, v in candidate.items() if k != "counts"}}
    if first is not None:
        _write(record, n)
        _say("tune: the improved network's spikes are not the exported network's; stopping")
        return 2

    resolution = float(plan["settings_resolution_ms"])
    _say("tune 2/2: threads and OpenMP at %g ms" % resolution)
    results = []
    for threads in plan["threads"]:
        for name, env in OMP_VARIANTS:
            m = _run("improved", n, int(threads), ticks, resolution, env)
            m["variant"] = name
            _say(_line("%d threads, %s" % (threads, name), m))
            results.append({k: v for k, v in m.items() if k != "counts"})
    quickest = min(r["ms_per_tick"] for r in results)
    chosen = min((r for r in results if r["ms_per_tick"] <= LATENCY_SLACK * quickest), key=lambda r: r["j_per_tick"])
    record["settings"] = {"variants": results, "chosen": chosen, "rule": "least J per tick within %.0f%% of the quickest" % (100 * (LATENCY_SLACK - 1))}
    _write(record, n)
    env_line = " ".join("%s=%s" % kv for kv in dict(OMP_VARIANTS)[chosen["variant"]].items())
    with open(SETTINGS, "w", encoding="utf-8") as stream:
        stream.write("# written by the tune step (tune/tiago_%d_dof.json); read by run.bash\n" % n)
        stream.write("TUNED_THREADS=%d\nTUNED_OMP=\"%s\"\n" % (chosen["threads"], env_line))
    _say(_line("chosen: %d threads, %s" % (chosen["threads"], chosen["variant"]), chosen))
    return 0


def _write(record: Dict[str, Any], n: int) -> None:
    with open(os.path.join(TUNE, "tiago_%d_dof.json" % n), "w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=1)
