"""The speed test's settings, measured before its runs (``python -m rak_energy_efficiency_benchmark tune``).

``measure``: one network (``exported``, ``improved`` or ``fast``) in this process, as the environment sets it up (the
OpenMP variables are read when NEST loads, so every variant runs in a process of its own). It runs the inputs of
``rak_tiago_inference/check.py`` (20 ticks holding test pair 0's start, then its goal) and holds the goal for the rest
of ``ticks``; it records every tick's output spike counts, its latency and the CPU package energy, and the idle power
just before. Printed as one JSON line.

``tune --part improved``: ``exported`` (the reference), then ``improved`` with each OpenMP variant. Every improved
variant's spike counts must equal the reference's on every tick, or it stops (exit 2) and says on which tick.
``tune --part fast`` (in the fast image): ``fast`` at 8 and at FAST_THREADS threads, each with every OpenMP variant.
Each part writes ``tune/tiago<n>.json`` (merged) and ``improved.env``: per level, the variant with the least energy
per tick unless its latency is more than 5% above the quickest one's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TUNE = os.path.join(HERE, "tune")
ENV_FILE = os.path.join(HERE, "improved.env")
OMP_VARIANTS = [("default", {}), ("passive", {"OMP_WAIT_POLICY": "passive"}),
                ("passive_bound", {"OMP_WAIT_POLICY": "passive", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})]
LATENCY_SLACK = 1.05


def measure(kind: str, n: int, threads: int, ticks: int) -> Dict[str, Any]:
    from rak_tiago_inference.check import inputs
    from rak_tiago_inference.network import ExportedNetwork
    from rak_tiago_inference.network_improved import FastNetwork, ImprovedNetwork

    from .power import Rapl, idle_power
    rapl = Rapl()
    folder = os.path.join(REPO, "rak_tiago_inference", "configs", "tiago%d" % n)
    t0 = time.perf_counter()
    net = {"exported": ExportedNetwork, "improved": ImprovedNetwork, "fast": FastNetwork}[kind](folder, threads)
    build_s = time.perf_counter() - t0
    idle_w = idle_power(rapl, 3.0)
    feed = inputs(n)
    feed += [feed[-1]] * max(0, ticks - len(feed))
    latency, energy, counts = [], [], []
    for q, lpy, p in feed[:ticks]:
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
    return {"kind": kind, "dof": n, "threads": threads, "ticks": ticks, "build_s": build_s, "idle_w": idle_w,
            "omp": {k: os.environ.get(k, "") for k in ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")},
            "ms_per_tick": 1e3 * float(np.median(lat)), "j_per_tick": float(np.median(en)),
            "j_per_tick_above": float(np.median(en - idle_w * lat)), "counts": counts}


def _run(kind: str, n: int, threads: int, ticks: int, env: Dict[str, str]) -> Dict[str, Any]:
    full = {k: v for k, v in os.environ.items() if not k.startswith("OMP_")}
    full.update(env)
    out = subprocess.run([sys.executable, "-B", "-m", "rak_energy_efficiency_benchmark", "measure", "--network", kind,
                          "--dof", str(n), "--threads", str(threads), "--ticks", str(ticks)],
                         env=full, cwd=REPO, check=True, stdout=subprocess.PIPE, universal_newlines=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _line(name: str, m: Dict[str, Any], extra: str = "") -> str:
    return "%-26s %3d threads  build %5.0f s  %8.1f ms/tick  %7.3f J/tick  %7.3f J/tick above idle %s" % (
        name, m["threads"], m["build_s"], m["ms_per_tick"], m["j_per_tick"], m["j_per_tick_above"], extra)


def _choose(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    quickest = min(r["ms_per_tick"] for r in results)
    fair = [r for r in results if r["ms_per_tick"] <= LATENCY_SLACK * quickest]
    return min(fair, key=lambda r: r["j_per_tick"])


def _first_difference(a: List[Any], b: List[Any]) -> Optional[int]:
    for t, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return t
    return None


def tune(part: str, n: int, ticks: int, fast_threads: int) -> int:
    os.makedirs(TUNE, exist_ok=True)
    path = os.path.join(TUNE, "tiago%d.json" % n)
    saved: Dict[str, Any] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    results: List[Dict[str, Any]] = []
    if part == "improved":
        _say("tune: exported network (the reference), %d ticks ..." % ticks)
        reference = _run("exported", n, 8, ticks, {})
        _say(_line("exported", reference))
        for name, env in OMP_VARIANTS:
            m = _run("improved", n, 8, ticks, env)
            m["variant"] = name
            first = _first_difference(reference["counts"], m["counts"])
            m["same_spikes"] = first is None
            _say(_line("improved/" + name, m, "same spikes" if first is None else "SPIKES DIFFER from tick %d" % first))
            if first is not None:
                _say("tune: the improved network's spikes are not the same as the exported network's; stopping")
                return 2
            results.append(m)
        saved["exported"] = {k: v for k, v in reference.items() if k != "counts"}
    else:
        for threads in sorted({8, int(fast_threads)}):
            for name, env in OMP_VARIANTS:
                m = _run("fast", n, threads, ticks, env)
                m["variant"] = name
                _say(_line("fast/%s" % name, m))
                results.append(m)
    chosen = _choose(results)
    saved[part] = {"variants": [{k: v for k, v in r.items() if k != "counts"} for r in results],
                   "chosen": {k: v for k, v in chosen.items() if k != "counts"}}
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(saved, stream, indent=1)
    _say(_line("chosen for %s: %s" % (part, chosen["variant"]), chosen))
    env_line = " ".join("%s=%s" % (k, v) for k, v in dict(OMP_VARIANTS)[chosen["variant"]].items())
    values = {}
    if os.path.exists(ENV_FILE):
        for line in open(ENV_FILE, encoding="utf-8"):
            if "=" in line and not line.startswith("#"):
                key, value = line.strip().split("=", 1)
                values[key] = value
    values["%s_ENV" % part.upper()] = '"%s"' % env_line
    if part == "fast":
        values["FAST_TUNED_THREADS"] = str(chosen["threads"])
    with open(ENV_FILE, "w", encoding="utf-8") as stream:
        stream.write("# written by: python -m rak_energy_efficiency_benchmark tune (see tune/tiago%d.json); read by run_improved.bash\n" % n)
        for key in sorted(values):
            stream.write("%s=%s\n" % (key, values[key]))
    return 0
