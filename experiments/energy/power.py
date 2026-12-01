"""CPU package energy from the processor's own counter (RAPL, read through Linux powercap).

``/sys/class/powercap/intel-rapl:0/energy_uj`` is the package's energy in microjoules since some start; it wraps at
``max_energy_range_uj``. AMD Zen processors (this machine: Ryzen 9 7900X) report it under the same name. The counter
is root-only by default; once after every boot::

    sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj

The counter covers the whole package (every core), so other programs add to it: run with the machine otherwise quiet.
The idle power measured before each run is subtracted in the analysis.
"""

from __future__ import annotations

import os
import time
from typing import List

HOST_COUNTER = "/sys/class/powercap/intel-rapl:0/energy_uj"
ROOT = os.environ.get("RAPL_ROOT", "/sys/class/powercap/intel-rapl:0")   # docker/run.bash --rapl: /rapl/intel-rapl:0


class Rapl:
    def __init__(self, root: str = ROOT) -> None:
        self.path = os.path.join(root, "energy_uj")
        try:
            with open(os.path.join(root, "max_energy_range_uj"), encoding="ascii") as stream:
                self.wrap = int(stream.read())
            self.read()
        except OSError as error:
            raise RuntimeError("cannot read %s (%s). Once after every boot, on the host: sudo chmod a+r %s"
                               % (self.path, error, HOST_COUNTER)) from error

    def read(self) -> int:
        with open(self.path, encoding="ascii") as stream:
            return int(stream.read())

    def joules(self, before: int, after: int) -> float:
        return ((after - before) % self.wrap) * 1e-6


def idle_power(rapl: Rapl, seconds: float = 10.0) -> float:
    """The package's power (W) with nothing of ours running, over ``seconds``."""

    e0, t0 = rapl.read(), time.perf_counter()
    time.sleep(float(seconds))
    e1, t1 = rapl.read(), time.perf_counter()
    return rapl.joules(e0, e1) / (t1 - t0)


def idle_trace(rapl: Rapl, seconds: float, bin_s: float, even: bool = False) -> List[float]:
    """The package's power (W) with nothing of ours running, in bins of ``bin_s`` over ``seconds``.

    ``even=False`` (every run before the speed test): bin k is timed from the end of the one before, so it lasts
    (k + 1) bins and the whole trace about bin_s * n (n + 1) / 2; each value is still that bin's mean power.
    ``even=True``: every bin lasts ``bin_s`` and the trace ``seconds`` (the file says ``"idle_bins": "even"``)."""

    out: List[float] = []
    e0, t0 = rapl.read(), time.perf_counter()
    start = t0
    for k in range(int(round(seconds / bin_s))):
        time.sleep(max(0.0, (start if even else t0) + (k + 1) * bin_s - time.perf_counter()))
        e1, t1 = rapl.read(), time.perf_counter()
        out.append(rapl.joules(e0, e1) / (t1 - t0))
        e0, t0 = e1, t1
    return out
