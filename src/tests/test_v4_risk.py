"""Offline checks for joint-risk features; no weights or API calls."""
import unittest

import numpy as np

from src.v4.risk import features

TEXT = "Tom does not sell 3 apples. Tom eats 3 pears."


class RiskFeatureTests(unittest.TestCase):
    def setUp(self):
        n = len(TEXT.split())
        self.keep, self.risk = np.linspace(.1, .9, n), np.full(n, .5)

    def at(self, *targets):
        return features(TEXT, [[TEXT.index(t), TEXT.index(t) + len(t)] for t in targets], self.keep, self.risk)

    def test_deleting_everything_loses_all_mass(self):
        row = features(TEXT, [[0, len(TEXT)]], self.keep, self.risk)
        self.assertAlmostEqual(row["keep_mass_lost"], 1)
        self.assertAlmostEqual(row["removed_words"], 1)

    def test_repeated_words_are_not_a_last_copy(self):
        self.assertEqual(self.at("Tom")["last_copy_lost"], 0)
        self.assertGreater(self.at("apples")["last_copy_lost"], 0)

    def test_content_flags(self):
        row = self.at("not", "3")
        self.assertGreater(row["negations_lost"], 0)
        self.assertGreater(row["digits_lost"], 0)
        self.assertEqual(self.at("sell")["digits_lost"], 0)


if __name__ == "__main__":
    unittest.main()
