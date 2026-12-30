"""Offline checks for picking a whole shortened prompt."""
import numpy as np
import pandas as pd

from src.v4.collect import FIXED
from src.v4.pick_version import VERSIONS, held_out, outcome, structure
from src.compressor.budget import words


def test_structure_clues():
    text = "Ann met Bob. Who is older than Ann?\n(A) Bob\n(B) Ann"
    gone = [[s, e] for s, e, w in words(text) if w in {"(A)", "older", "than"}]
    got = structure(text, gone)
    assert got["options_lost"] == 0.5 and np.isclose(got["ask_lost"], 2 / 5)
    assert got["relations_lost"] == 1.0 and got["names_lost"] == 0.0 and np.isclose(got["longest_gap"], np.log(3))
    assert set(structure(text, []).values()) == {0.0}


def test_outcome_compares_with_llmlingua2_at_the_same_cost():
    # v3 is right only on "a", LLMLingua-2 only on "b"; picking the right one wins half a question.
    long = pd.DataFrame([{"uid": u, "method": m, "ratio": r, "cost": r, "correct": int((u == "a") == (m == "fixed"))}
                         for u in "ab" for m, r in VERSIONS])
    delta, summary = outcome(long, long.correct * 10.0, price=1.0)
    assert summary["kept"] == FIXED[0] and summary["accuracy"] == 1.0 and summary["picked_llmlingua2"] == 0.5
    assert np.isclose(delta.mean(), 0.5)


def test_held_out_never_uses_the_same_family():
    # The clue is pure family identity with random answers: leaking would look predictive.
    rng = np.random.default_rng(1)
    long = pd.DataFrame({"family": [f"f{i}" for i in range(40) for _ in range(4)], "correct": np.repeat(rng.integers(0, 2, 40), 4)})
    for i in range(40):
        long[f"x{i}"] = (long.family == f"f{i}").astype(float)
    p = held_out(long, [f"x{i}" for i in range(40)], repeats=2)
    assert np.corrcoef(p, long.correct)[0, 1] < 0.1
