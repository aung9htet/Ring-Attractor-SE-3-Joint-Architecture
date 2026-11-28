"""The machine set-up a run saw, recorded into its result file (``machine.env`` says what it should be)."""

from __future__ import annotations

import os
from typing import Any, Dict

HERE = os.path.dirname(os.path.abspath(__file__))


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
        with open(path, encoding="ascii") as stream:
            return stream.read().strip()
    except OSError:
        return ""


def state() -> Dict[str, Any]:
    """What this process actually has: CPUs, RAM limit, clock settings, load; and machine.env."""

    cpus = sorted(os.sched_getaffinity(0))
    cpu = "/sys/devices/system/cpu/cpu%d/cpufreq/" % cpus[0]
    memory = _read("/sys/fs/cgroup/memory.max")
    return {"cpus": cpus, "memory_max_bytes": int(memory) if memory.isdigit() else memory,
            "swap_max": _read("/sys/fs/cgroup/memory.swap.max"),
            "boost": _read("/sys/devices/system/cpu/cpufreq/boost"),
            "governor": _read(cpu + "scaling_governor"), "epp": _read(cpu + "energy_performance_preference"),
            "max_khz": _read(cpu + "scaling_max_freq"), "loadavg": _read("/proc/loadavg"), "config": config()}


def load() -> str:
    return _read("/proc/loadavg")
