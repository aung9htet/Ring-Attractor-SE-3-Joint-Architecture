"""One DLS IK reach and one RAK (exported, 1 DoF) reach on the kinematic arm, metered with a fake counter (energy grows
at 50 W of wall time), so the test runs without access to the CPU's counter."""

import os
import tempfile
import time
import unittest
from unittest import mock

from rak_energy_efficiency_benchmark import run as runner
from rak_energy_efficiency_benchmark import power


class FakeRapl:
    wrap = 2 ** 40

    def read(self):
        return int(time.perf_counter() * 50e6)            # 50 W in microjoules

    def joules(self, before, after):
        return ((after - before) % self.wrap) * 1e-6


class RunTest(unittest.TestCase):
    def check(self, controller, n):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner, "RESULTS", tmp), \
                mock.patch.object(power, "Rapl", FakeRapl), mock.patch.object(power, "idle_power", lambda r, s: 10.0):
            path = runner.run(controller, n, pairs=1, any_resources=True)
            row = runner.read(path)["rows"][0]
            self.assertEqual(len(row["latency_s"]), len(row["energy_j"]))
            self.assertGreater(len(row["latency_s"]), 5)
            for t, e in zip(row["latency_s"], row["energy_j"]):
                self.assertAlmostEqual(e, 50.0 * t, delta=1e-4 + 0.01 * e)   # energy = 50 W x the metered time
            self.assertEqual(row["idle_w"], 10.0)

    def test_dls_ik(self):
        self.check("dls_ik", 7)

    def test_rak_export(self):
        self.check("rak", 1)


if __name__ == "__main__":
    unittest.main()
