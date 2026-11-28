"""Every exported config describes its weights file: ids in range, every input and output there, sizes that agree."""

import json
import os
import unittest

import numpy as np

from rak_tiago_inference.export import CONFIGS


class ConfigsTest(unittest.TestCase):
    def test_each_exported_dof(self):
        found = sorted(d for d in os.listdir(CONFIGS) if d.startswith("tiago")) if os.path.isdir(CONFIGS) else []
        if not found:
            self.skipTest("nothing exported yet (python -m rak_tiago_inference export)")
        for name in found:
            n = int(name[len("tiago"):])
            with open(os.path.join(CONFIGS, name, "config.json"), encoding="utf-8") as stream:
                c = json.load(stream)
            w = np.load(os.path.join(CONFIGS, name, "weights.npz"))
            nodes = w["node_model"].size
            self.assertEqual(c["arm"]["chain"], name)
            self.assertEqual(len(c["inputs"]["joint_rings"]), n)
            self.assertEqual(len(c["outputs"]["written_goal_rings"]), n)
            self.assertEqual(c["task"], "pose" if n >= 6 else "position")
            self.assertEqual("goal_rings" in c["inputs"], n >= 6)
            self.assertIn("goal_sources", c["inputs"])
            self.assertEqual(w["indptr"].size, nodes + 1)
            self.assertEqual(int(w["indptr"][-1]), c["synapses"])
            self.assertEqual(w["target"].size, c["synapses"])
            self.assertLessEqual(int(w["target"].max()), nodes)
            for ring in c["inputs"]["joint_rings"] + c["inputs"].get("goal_rings", []):
                self.assertEqual(len(ring["generators"]), ring["map"]["size"])
            for ring in c["outputs"]["written_goal_rings"]:
                self.assertEqual(len(ring["neurons"]), ring["map"]["size"])
                self.assertLessEqual(max(ring["neurons"]), nodes)
            for i, source in enumerate(c["inputs"]["goal_sources"]):
                self.assertEqual(w["goal_source_%d/gain_x" % i].size, len(source["neurons"]))


if __name__ == "__main__":
    unittest.main()
