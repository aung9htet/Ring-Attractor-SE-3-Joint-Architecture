"""A RAK reach with the arm on the kinematic plant (about a minute): the run file, its rows, and resuming."""

import os
import tempfile
import unittest
from unittest import mock

from franka_rak import run


class RunTest(unittest.TestCase):
    def test_reach_writes_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run, "RESULTS", tmp):
            path = run.reach("light", pairs=1)
            self.assertEqual(path, os.path.join(tmp, "light.json"))
            document = run.read(path)
            self.assertEqual(document["design"]["task"], "pose")
            self.assertEqual([r["index"] for r in document["rows"]], [0])
            before = os.path.getmtime(path)
            run.reach("light", pairs=1)                         # nothing left to run: the file is not rewritten
            self.assertEqual(os.path.getmtime(path), before)


if __name__ == "__main__":
    unittest.main()
