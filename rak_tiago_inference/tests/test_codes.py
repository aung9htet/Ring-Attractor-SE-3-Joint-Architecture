"""network.py writes the ring codes out (so the exported network needs no code of the model): they must equal the
model's own (``ring_attractor_kinematics.neurons.ring_layout``) exactly."""

import unittest

import numpy as np

from rak_tiago_inference import network
from reaching_benchmark.geometry.chains import get_chain
from ring_attractor_kinematics.neurons.ring_layout import STIMULUS_HALF_WIDTH, STIMULUS_RATE_HZ, RingMap, fractional_bump_rates


def as_dict(m: RingMap) -> dict:
    return {"size": m.size, "lower": m.lower, "upper": m.upper, "circular": m.circular, "arc_fraction": m.arc_fraction}


class CodesTest(unittest.TestCase):
    def test_codes_equal_the_model(self):
        rng = np.random.default_rng(20261128)
        maps = [RingMap.for_joint(j, 180) for j in get_chain("tiago7").joints] + [RingMap.circle(180)]
        for m in maps:
            d = as_dict(m)
            for _ in range(50):
                a = float(rng.uniform(m.lower - 0.3, m.upper + 0.3))
                self.assertEqual(network.position(d, a), m.position(a))
                p = m.position(a)
                self.assertEqual(network.angle(d, p), m.angle(p))
                np.testing.assert_array_equal(network.bump_rates(m.size, p, STIMULUS_HALF_WIDTH, STIMULUS_RATE_HZ),
                                              fractional_bump_rates(m.size, p))
                counts = rng.poisson(3.0, m.size).astype(float)
                self.assertEqual(network.centre(d, counts), m.population_vector_index(counts))
            self.assertTrue(np.isnan(network.centre(d, np.zeros(m.size))))


if __name__ == "__main__":
    unittest.main()
