"""Offline checks of the v4 stopping rule with a fake two-headed scorer."""
import unittest

import numpy as np

from src.compressor.budget import TokenCounter, words
from src.v4 import compress as v4

COUNT = TokenCounter("regex-test-only")
SAFE = " ".join(f"filler{i}" for i in range(20))
RISKY = " ".join(f"key{i}" for i in range(20))


class Fake:
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        units = [w for _, _, w in words(text)]
        return np.linspace(0, 1, len(units)), np.array([.9 if w.startswith("key") else .1 for w in units])


class CompressTests(unittest.TestCase):
    def test_one_pass_path_matches_v3_order(self):
        path = v4.deletion_path(SAFE, Fake(), COUNT)
        self.assertEqual(v4.at_ratio(path, .5)[2], v4.select_to_budget(SAFE, Fake()(SAFE)[0], .5, COUNT).text)

    def test_fill_reproduces_v3_when_nothing_is_rescored(self):
        text = "a, b (c) dd; e-f g? hh, i j. k l"
        for ratio in (.4, .5, .6, .75):
            path = v4.deletion_path(text, Fake(), COUNT)
            self.assertEqual(v4.fill(text, path, ratio, COUNT),
                             v4.select_to_budget(text, Fake()(text)[0], ratio, COUNT).text)

    def test_steps_rescore_the_remaining_text(self):
        once, steps = Fake(), Fake()
        v4.deletion_path(SAFE, once, COUNT)
        v4.deletion_path(SAFE, steps, COUNT, .1)
        self.assertEqual(once.calls, 1)
        self.assertGreater(steps.calls, 5)

    def test_risky_questions_keep_more_at_the_same_average(self):
        paths = [v4.deletion_path(t, Fake(), COUNT, .1) for t in (SAFE, RISKY)]
        limit = v4.calibrate(paths, .6)
        safe, risky = (v4.at_risk(p, limit)[0] for p in paths)
        self.assertGreater(risky, safe)
        self.assertLessEqual((safe + risky) / 2, .6)
        self.assertGreaterEqual(safe, v4.FLOOR)


if __name__ == "__main__":
    unittest.main()
