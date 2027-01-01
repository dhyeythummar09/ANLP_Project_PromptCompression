"""Budget rules must respect the mean budget and spend it where it helps."""
import unittest

import numpy as np

from src.v4.analyse import allocate, threshold

COST = np.tile([.4, .5, .6, .75], (100, 1))
EASY = np.arange(100) % 2 == 0


class BudgetRuleTests(unittest.TestCase):
    def test_allocate_uses_the_budget_on_fragile_questions(self):
        value = np.where(EASY[:, None], [[1, 1, 1, 1]], [[0, 0, 0, 1]]).astype(float)
        pick = allocate(value, COST, .55)
        spent = COST[np.arange(100), pick].mean()
        self.assertLessEqual(spent, .55 + 1e-9)
        self.assertGreater(spent, .545)
        self.assertTrue((pick[EASY] == 0).all())

    def test_threshold_respects_the_budget(self):
        amount = np.where(EASY[:, None], [[1, .8, .5, .2]], [[4, 3, 2, .5]])
        pick = threshold(amount, .55, COST)
        self.assertLessEqual(COST[np.arange(100), pick].mean(), .55)
        self.assertLess(pick[EASY].max(), pick[~EASY].min())


if __name__ == "__main__":
    unittest.main()
