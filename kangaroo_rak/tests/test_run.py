"""A DLS IK reach on a Kangaroo arm (kinematic plant): the run file, its rows, and resuming without redoing a pair."""

import os
import tempfile
import unittest
from unittest import mock

from kangaroo_rak import run


class RunTest(unittest.TestCase):
    def test_reach_writes_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run, "RESULTS", tmp):
            path = run.reach("dls", "left", "light", pairs=1)
            self.assertEqual(path, os.path.join(tmp, "dls", "light_left.json"))
            document = run.read(path)
            self.assertEqual(document["arm"], "kangaroo_left4")
            self.assertEqual(document["design"]["task"], "position")
            self.assertEqual([r["index"] for r in document["rows"]], [0])
            self.assertTrue(document["rows"][0]["reached"])
            before = os.path.getmtime(path)
            run.reach("dls", "left", "light", pairs=1)            # nothing left to run: the file is not rewritten
            self.assertEqual(os.path.getmtime(path), before)


if __name__ == "__main__":
    unittest.main()
