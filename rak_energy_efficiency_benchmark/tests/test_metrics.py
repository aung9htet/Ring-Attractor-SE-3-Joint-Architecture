"""metrics.py: ms/s and J/s from per-tick records, the same for any device."""

import unittest

from rak_energy_efficiency_benchmark import metrics


def document(latency, energy, idle_w=2.0, tick_s=0.05):
    return {"tick_s": tick_s, "rows": [{"latency_s": latency, "energy_j": energy, "idle_w": idle_w}],
            "resources": {"label": "test", "as_set_up": True, "differences": []}}


class MetricsTest(unittest.TestCase):
    def test_slower_than_real_time(self):
        # 4 ticks (0.2 s of reach) of 0.1 s each at 12 W total, 2 W baseline: 0.4 s computing, 4.8 J, of which 0.8 J
        # baseline: 2000 ms/s, 24 J/s total, 20 J/s above
        m = metrics.run(document([0.1] * 4, [1.2] * 4))
        self.assertAlmostEqual(m["ms_per_s"], 2000.0)
        self.assertAlmostEqual(m["j_per_s_total"], 24.0)
        self.assertAlmostEqual(m["j_per_s_above"], 20.0)
        self.assertAlmostEqual(m["j_per_s_total_paced"], 24.0)         # no waiting when slower than real time

    def test_faster_than_real_time_paced(self):
        # 10 ms of computing per 50 ms tick at 12 W: the paced device waits 40 ms per tick at 2 W
        m = metrics.run(document([0.01] * 4, [0.12] * 4))
        self.assertAlmostEqual(m["ms_per_s"], 200.0)
        self.assertAlmostEqual(m["j_per_s_total"], 2.4)
        self.assertAlmostEqual(m["j_per_s_total_paced"], 2.4 + 2.0 * 0.8)
        self.assertAlmostEqual(m["j_per_s_above"], 2.0)

    def test_problems(self):
        self.assertEqual(metrics.problems(document([0.1], [1.0])), [])
        bad = document([0.1], [1.0])
        del bad["resources"]
        del bad["rows"][0]["idle_w"]
        self.assertEqual(len(metrics.problems(bad)), 2)


if __name__ == "__main__":
    unittest.main()
