"""Offline check that random deletions match the safe deletion they stand in for."""
import random
import unittest

from src.analysis.matched_control import random_pieces

TEXT = " ".join(f"word{i % 7}{'x' * (i % 4)}" for i in range(80))


class MatchedControlTests(unittest.TestCase):
    def test_pieces_match_amount_without_overlap(self):
        spans = [[0, 6], [20, 41], [100, 118]]
        target = sum(e - s for s, e in spans)
        for seed in range(20):
            pieces = random_pieces(TEXT, spans, random.Random(seed))
            self.assertLessEqual(abs(sum(e - s for s, e in pieces) - target) / target, 0.1)
            self.assertTrue(all(a[1] < b[0] for a, b in zip(pieces, pieces[1:])))
            self.assertTrue(all(s == 0 or TEXT[s - 1] == " " for s, _ in pieces))


if __name__ == "__main__":
    unittest.main()
