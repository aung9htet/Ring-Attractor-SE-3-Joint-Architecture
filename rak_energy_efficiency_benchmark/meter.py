"""Per tick of a reach: how long the controller computed (latency) and the CPU package energy spent meanwhile.

Every controller of the shared closed loop (``reaching_benchmark.closed_loop.ClosedLoop``) does its work in two hooks
per 50 ms tick: ``targets()`` (where the joints go) and ``advance()`` (it sees the new joint angles; for the RAK model,
one 50 ms network step). The meter wraps both on the loop object, times them with ``perf_counter`` and reads the
energy counter around them. The plant's step between them is not counted. Only ticks of a reach are recorded (between
``start`` and ``stop``), not placement or warm-up.

A fast controller's tick (DLS IK: tens of microseconds) is shorter than the counter's update interval (about 1 ms),
so one tick's energy is 0 or one update; summed over many ticks it is unbiased. The analysis therefore averages power
over a window of ticks.
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Tuple

from .power import Rapl


class Meter:
    def __init__(self, loop: Any, rapl: Rapl) -> None:
        self.rapl = rapl
        self.active = False
        self.latency: List[float] = []
        self.energy: List[float] = []
        self._latency = self._energy = 0.0
        loop.targets = self._wrap(loop.targets, end_of_tick=False)
        loop.advance = self._wrap(loop.advance, end_of_tick=True)

    def _wrap(self, call: Callable[..., Any], end_of_tick: bool) -> Callable[..., Any]:
        def metered(*args: Any, **kwargs: Any) -> Any:
            if not self.active:
                return call(*args, **kwargs)
            e0 = self.rapl.read()
            t0 = time.perf_counter()
            out = call(*args, **kwargs)
            t1 = time.perf_counter()
            e1 = self.rapl.read()
            self._latency += t1 - t0
            self._energy += self.rapl.joules(e0, e1)
            if end_of_tick:
                self.latency.append(self._latency)
                self.energy.append(self._energy)
                self._latency = self._energy = 0.0
            return out
        return metered

    def start(self) -> None:
        self.latency, self.energy = [], []
        self._latency = self._energy = 0.0
        self.active = True

    def stop(self) -> Tuple[List[float], List[float]]:
        self.active = False
        return self.latency, self.energy
