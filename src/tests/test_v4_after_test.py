"""Offline checks for the checks added after the final test."""
import numpy as np
import pandas as pd
import pytest

from src.v4.after_test import attach, deleted_words, gain
from src.v4.budget import logistic
from src.v4.collect import FIXED


def test_deleted_words_follow_source_order():
    text = "Tom has 3 apples, and Tom eats 1."
    gone = [text[s:e] for s, e in deleted_words(text, "Tom 3 apples eats 1")]
    assert gone == ["has", "and", "Tom"]
    assert deleted_words(text, text) == []
    with pytest.raises(ValueError):
        deleted_words(text, "apples Tom has")


def options(value):
    return pd.DataFrame([{"uid": u, "ratio": r, "cost": r, "x": v} for u, row in value.items() for r, v in zip(FIXED, row)])


def test_gain_is_measured_at_the_same_mean_tokens():
    model = {"columns": ["x"], "mean": [0.0], "scale": [1.0], "coef": [1.0], "intercept": 0.0, "prices": {"0.5": 1.0}}
    long = options({"easy": [5, 5, 5, 5], "hard": [-9, -9, -9, 9]})
    right = pd.Series({("easy", r): 1 for r in FIXED} | {("hard", r): int(r == 0.75) for r in FIXED})
    delta, pick, summary = gain(model, attach(long, right), 0.5)
    assert pick.tolist() == [0, 3] and np.isclose(summary["kept"], 0.575)
    assert summary["accuracy"] == 1.0 and np.isclose(summary["fixed_at_same_cost"], 0.5)
    assert np.isclose(delta.mean(), 0.5)


def test_missing_budget_is_refused():
    with pytest.raises(ValueError):
        attach(options({"a": [1, 1, 1, 1]}).iloc[:3], pd.Series({("a", r): 1 for r in FIXED}))


def test_logistic_reaches_the_penalised_optimum():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = (rng.random(300) < 1 / (1 + np.exp(-(x @ [1.0, -2.0, 0.0] + 0.5)))).astype(float)
    coef, intercept = logistic(x, y)
    p = 1 / (1 + np.exp(-(x @ coef + intercept)))
    assert np.allclose(coef + 0.3 * x.T @ (p - y), 0, atol=1e-8) and abs((p - y).sum()) < 1e-8
