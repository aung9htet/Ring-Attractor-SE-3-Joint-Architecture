"""The study's tune step, before any run (``python -m experiments.supplementary.resolution tune``), in the fast image on
the pinned machine: which NEST thread count and OpenMP waiting setting run the RAK model with the least energy.

The trained network of ``tune.config`` (experiment.yaml) runs the lean loop (``RakModel.tick``) with ``tune.settings``,
with each thread count and each OpenMP setting, each in a process of its own (OpenMP reads its settings when NEST
loads), for ``tune.ticks`` ticks of moving inputs (``rak_training/verify.py: inputs``): ms and J per tick from the
CPU package's energy counter. The one with the least energy per tick is kept, unless its latency is more than 5%
above the quickest one's; every setting of the study then runs with it (``tune/settings.env``; every number in
``tune/record.json``). Whether the lean loop is exact is not tune's question: ``python -m rak_training verify`` is.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict

import numpy as np

from .study import HERE, REPO, load

OMP_VARIANTS = [("default", {}), ("passive", {"OMP_WAIT_POLICY": "passive"}),
                ("passive_bound", {"OMP_WAIT_POLICY": "passive", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})]
OMP_KEYS = ("OMP_WAIT_POLICY", "OMP_PROC_BIND", "OMP_PLACES")
LATENCY_SLACK = 1.05
TUNE = os.path.join(HERE, "tune")
SETTINGS = os.path.join(TUNE, "settings.env")


def measure(config: str, settings_name: str, threads: int, ticks: int) -> Dict[str, Any]:
    """One process: the lean loop's ms and J per tick (and the idle power just before)."""

    from experiments.energy.power import Rapl, idle_power
    from rak_inference.model import RakModel
    from rak_training.verify import inputs

    rapl = Rapl()
    started = time.perf_counter()
    model = RakModel(config, settings_name, seed=1, threads=threads)
    load_s = time.perf_counter() - started
    idle_w = idle_power(rapl, 3.0)
    feed = inputs(model.network.chain)
    feed = (feed * (ticks // len(feed) + 1))[:ticks]
    latency, energy = [], []
    for tick in feed:
        e0, t0 = rapl.read(), time.perf_counter()
        model.tick(*tick)
        t1, e1 = time.perf_counter(), rapl.read()
        latency.append(t1 - t0)
        energy.append(rapl.joules(e0, e1))
    lat, en = np.array(latency), np.array(energy)
    return {"config": config, "settings": settings_name, "threads": threads, "ticks": ticks, "load_s": load_s, "idle_w": idle_w,
            "omp": {k: os.environ.get(k, "") for k in OMP_KEYS}, "ms_per_tick": 1e3 * float(np.median(lat)),
            "j_per_tick": float(np.median(en)), "j_per_tick_above": float(np.median(en - idle_w * lat))}


def _run(config: str, settings_name: str, threads: int, ticks: int, env: Dict[str, str]) -> Dict[str, Any]:
    full = {k: v for k, v in os.environ.items() if k not in OMP_KEYS}
    full.update(env)
    out = subprocess.run([sys.executable, "-B", "-m", "experiments.supplementary.resolution", "measure", "--config", config,
                          "--settings", settings_name, "--threads", str(threads), "--ticks", str(ticks)],
                         env=full, cwd=REPO, check=True, stdout=subprocess.PIPE, universal_newlines=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def tune() -> int:
    plan = load()["tune"]
    os.makedirs(TUNE, exist_ok=True)
    results = []
    for threads in plan["threads"]:
        for name, env in OMP_VARIANTS:
            m = _run(plan["config"], plan["settings"], int(threads), int(plan["ticks"]), env)
            m["variant"] = name
            results.append(m)
            print("%2d threads, %-14s %8.1f ms/tick %8.3f J/tick %8.3f J/tick above idle" % (
                threads, name, m["ms_per_tick"], m["j_per_tick"], m["j_per_tick_above"]), file=sys.stderr, flush=True)
    quickest = min(r["ms_per_tick"] for r in results)
    chosen = min((r for r in results if r["ms_per_tick"] <= LATENCY_SLACK * quickest), key=lambda r: r["j_per_tick"])
    with open(os.path.join(TUNE, "record.json"), "w", encoding="utf-8") as stream:
        json.dump({"plan": plan, "variants": results, "chosen": chosen,
                   "rule": "least J per tick within %.0f%% of the quickest" % (100 * (LATENCY_SLACK - 1))}, stream, indent=1)
    env_line = " ".join("%s=%s" % kv for kv in dict(OMP_VARIANTS)[chosen["variant"]].items())
    with open(SETTINGS, "w", encoding="utf-8") as stream:
        stream.write("# written by the tune step (tune/record.json); read by run.bash\n")
        stream.write("TUNED_THREADS=%d\nTUNED_OMP=\"%s\"\n" % (chosen["threads"], env_line))
    print("chosen: %d threads, %s" % (chosen["threads"], chosen["variant"]), file=sys.stderr, flush=True)
    return 0
