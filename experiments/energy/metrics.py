"""The two numbers every device is compared on, computed the same way from any result file (CPU or SpiNNaker2):

* **ms/s:** milliseconds of computing per second of reach time. Reach time is the controller's own time, one 50 ms
  control tick per step of the loop, the same on every device. 1000 ms/s is real time; below it, the device keeps up.
* **J/s:** joules per second of reach time (equal to watts when the device runs exactly in real time), two ways:
  - **total:** everything the device's meter counts, its baseline included (CPU: the whole package; SpiNNaker2: the
    chip's voltage domains, periphery, I/O and clock included, as the SpiNNaker2 paper measures it);
  - **above baseline:** total minus baseline power x the time it was counted over: what running the controller adds.

Two ways to count time, because a device paced in real time (SpiNNaker2 runs on a timer: it sleeps until the next
tick) also spends baseline power while it waits, and a CPU run back-to-back does not:
  - **computing:** only while computing (the CPU runs as recorded);
  - **paced:** every tick lasts at least 50 ms; when computing ends sooner, the rest is spent at baseline power. A run
    slower than real time is the same both ways. Compare SpiNNaker2 with the CPU's *paced* numbers.

The file shape (``run.py`` writes it; a SpiNNaker2 run writes the same): per reach, ``latency_s`` and ``energy_j``
per control tick (energy: total, baseline included) and ``idle_w`` (baseline power, measured on the same meter);
``tick_s`` for the file.
"""

from __future__ import annotations

from typing import Any, Dict, List

REQUIRED = ("latency_s", "energy_j", "idle_w")


def problems(document: Dict[str, Any]) -> List[str]:
    """What keeps a result file from being compared (empty: nothing)."""

    out = []
    if not document.get("rows"):
        out.append("no reaches")
    if "tick_s" not in document:
        out.append("no tick_s")
    resources = document.get("resources") or {}
    if not resources.get("label"):
        out.append("no resources (what it was measured on)")
    elif not resources.get("as_set_up", False):
        out.append("not measured as set up: " + "; ".join(resources.get("differences", [])))
    for i, row in enumerate(document.get("rows", [])):
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            out.append("reach %d lacks %s" % (i, ", ".join(missing)))
        elif len(row["latency_s"]) != len(row["energy_j"]):
            out.append("reach %d: latency_s and energy_j differ in length" % i)
    return out


def reach(row: Dict[str, Any], tick_s: float) -> Dict[str, float]:
    """One reach's ms/s and J/s (computing and paced; total and above baseline)."""

    latency, energy, idle = row["latency_s"], row["energy_j"], float(row["idle_w"])
    reach_s = len(latency) * tick_s
    computing_s = sum(latency)
    total = sum(energy)
    waiting_s = sum(max(0.0, tick_s - l) for l in latency)
    return {"reach_s": reach_s, "ticks": len(latency), "ms_per_s": 1e3 * computing_s / reach_s,
            "j_per_s_total": total / reach_s, "j_per_s_above": (total - idle * computing_s) / reach_s,
            "j_per_s_total_paced": (total + idle * waiting_s) / reach_s,
            "j_per_s_above_paced": (total - idle * computing_s) / reach_s,
            "baseline_w": idle, "j_per_reach_above": total - idle * computing_s}


def run(document: Dict[str, Any]) -> Dict[str, float]:
    """The run's numbers: every reach pooled (sums over all ticks), and the reach count."""

    tick = float(document["tick_s"])
    rows = document["rows"]
    pooled = {"latency_s": [l for r in rows for l in r["latency_s"]], "energy_j": [e for r in rows for e in r["energy_j"]],
              "idle_w": sum(float(r["idle_w"]) * len(r["latency_s"]) for r in rows) / sum(len(r["latency_s"]) for r in rows)}
    out = reach(pooled, tick)
    out["reaches"] = len(rows)
    out["j_per_reach_above"] /= len(rows)
    return out
