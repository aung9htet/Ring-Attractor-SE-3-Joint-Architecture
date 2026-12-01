"""The resources a result is defined for: ``machine.env`` (what was asked), the hardware, and what the run had.

Every result file stores ``resources()`` under ``"resources"``; ``results/energy/resources.json`` lists, for the whole
results folder, the set-up and which files were measured with it. A run does not add reaches to a file measured on
other resources (``same_set_up``).
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
#: where every run is written and read (run, status, compare)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "energy")
SET_UP_KEYS = ("BENCH_CPUS", "RESERVED_CPUS", "HOST_CPUS", "THREADS", "MEMORY", "BOOST", "GOVERNOR", "IDLE_S",
               "IDLE_AROUND_S", "REACH_S")


def config() -> Dict[str, str]:
    """``machine.env`` as a dict (KEY=VALUE lines, # comments)."""

    values = {}
    with open(os.path.join(HERE, "machine.env"), encoding="utf-8") as stream:
        for line in stream:
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def _read(path: str) -> str:
    try:
        with open(path, encoding="ascii", errors="replace") as stream:
            return stream.read().strip()
    except OSError:
        return ""


def cpu_list(text: str) -> List[int]:
    """``"4-11,16"`` (or systemd's ``"4-11 16"``) -> [4, ..., 11, 16]."""

    out: List[int] = []
    for part in text.replace(",", " ").split():
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(out)


def size_bytes(text: str) -> int:
    text = text.strip().lower()
    scale = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}.get(text[-1:], 1)
    return int(float(text.rstrip("kmgtb") or 0) * scale)


def hardware() -> Dict[str, Any]:
    cpuinfo = _read("/proc/cpuinfo")
    model = next((l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")), "")
    cores = {l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("core id")}
    memory = next((l.split()[1] for l in _read("/proc/meminfo").splitlines() if l.startswith("MemTotal")), "0")
    return {"cpu_model": model, "logical_cpus": os.cpu_count(), "physical_cores": len(cores) or None,
            "ram_bytes": int(memory) * 1024, "kernel": platform.release(),
            "energy_counter": "RAPL package (powercap intel-rapl:0)", "gpu": "none (not given to the run container)"}


def had() -> Dict[str, Any]:
    """What this process actually has."""

    cpus = sorted(os.sched_getaffinity(0))
    cpu = "/sys/devices/system/cpu/cpu%d/cpufreq/" % cpus[0]
    memory = _read("/sys/fs/cgroup/memory.max")
    return {"cpus": cpus, "memory_max_bytes": int(memory) if memory.isdigit() else memory,
            "swap_max": _read("/sys/fs/cgroup/memory.swap.max"),
            "boost": _read("/sys/devices/system/cpu/cpufreq/boost"),
            "governor": _read(cpu + "scaling_governor"), "epp": _read(cpu + "energy_performance_preference"),
            "max_khz": _read(cpu + "scaling_max_freq"), "loadavg": load(),
            # set by run_all.bash from the host: the CPUs every other program was kept on
            "others_on": os.environ.get("BENCH_OTHERS_ON", "")}


def resources(threads: int, device: str = "cpu", profile: str = "default") -> Dict[str, Any]:
    """The resources a run is defined for, and whether it really had them. ``profile="fast"`` (an inference configuration on the fast image): the
    same cores with both threads of each (FAST_CPUS), so ``set_up`` records BENCH_CPUS = FAST_CPUS, no reserved
    siblings and PROFILE = fast; every other run keeps machine.env's set-up as it is."""

    values = config()
    asked = {k: v for k, v in values.items() if k in SET_UP_KEYS}
    if profile == "fast":
        asked.update(BENCH_CPUS=values["FAST_CPUS"], RESERVED_CPUS="none", PROFILE="fast")
    asked["THREADS"] = str(threads)
    got, hw = had(), hardware()
    differences = []
    if got["cpus"] != cpu_list(asked.get("BENCH_CPUS", "")):
        differences.append("CPUs %s, not %s" % (got["cpus"], asked.get("BENCH_CPUS")))
    if got["memory_max_bytes"] != size_bytes(asked.get("MEMORY", "0")) or got["swap_max"] != "0":
        differences.append("RAM limit %s (swap %s), not %s without swap" % (got["memory_max_bytes"], got["swap_max"], asked.get("MEMORY")))
    if got["boost"] != asked.get("BOOST"):
        differences.append("boost %s, not %s" % (got["boost"], asked.get("BOOST")))
    if got["governor"] != asked.get("GOVERNOR"):
        differences.append("governor %s, not %s" % (got["governor"], asked.get("GOVERNOR")))
    if cpu_list(got["others_on"]) != cpu_list(asked.get("HOST_CPUS", "")):
        differences.append("other programs on %s, not %s" % (got["others_on"] or "every CPU", asked.get("HOST_CPUS")))
    if threads > len(got["cpus"]):
        differences.append("%d threads on %d CPUs" % (threads, len(got["cpus"])))
    cores = len(cpu_list(asked.get("BENCH_CPUS", ""))) // (2 if profile == "fast" else 1)
    label = "%s, %d cores (CPUs %s, %s), %d threads, %s RAM, boost %s, %s governor, %s" % (
        hw["cpu_model"], cores, asked.get("BENCH_CPUS"),
        "both threads of each core" if profile == "fast" else "siblings empty", threads,
        asked.get("MEMORY"), "off" if asked.get("BOOST") == "0" else "on", asked.get("GOVERNOR"),
        "CPU" if device == "cpu" else device)
    return {"label": label, "device": device, "hardware": hw, "set_up": asked, "had": got,
            "as_set_up": not differences, "differences": differences}


def same_set_up(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Two results' resources can be pooled: the same hardware, set-up and device."""

    keep = ("cpu_model", "logical_cpus", "ram_bytes")
    return (a.get("device") == b.get("device") and a.get("set_up") == b.get("set_up")
            and all(a.get("hardware", {}).get(k) == b.get("hardware", {}).get(k) for k in keep))


def load() -> str:
    return _read("/proc/loadavg")
