"""The split counts only questions answered in full, and never mixes kept with lost critical spans."""
import pandas as pd
import pytest

from src.analysis.critical_kept import rate, split

PROMPTS = pd.DataFrame({"uid": list("abcde"), "method": "m", "target_ratio": 0.5, "base_group_id": list("abcde"),
                        "crit_total": [2, 2, 1, 0, 1], "crit_kept": [2, 1, 1, 0, 1]})


def answers(full, short):
    rows = [(u, "none", 1.0, r) for u, r in zip("abcde", full)] + [(u, "m", 0.5, r) for u, r in zip("abcde", short)]
    return pd.DataFrame(rows, columns=["uid", "method", "target_ratio", "right"])


def test_split_uses_answered_questions_with_a_critical_span():
    got = split(PROMPTS, answers([1, 1, 1, 1, 0], [0, 0, 1, 0, 0]), "m", 0.5)
    assert (got["all_kept"]["failed"], got["all_kept"]["questions"]) == (1, 2)  # a and c; d has no critical span, e fails in full
    assert (got["some_lost"]["failed"], got["some_lost"]["questions"]) == (1, 1)


def test_missing_answers_are_refused():
    with pytest.raises(ValueError):
        split(PROMPTS, answers([1] * 5, [1] * 5).iloc[:-1], "m", 0.5)


def test_rate_resamples_families():
    got = rate([1, 1, 0, 0], ["x", "x", "y", "y"])
    assert got["rate"] == 0.5 and got["families"] == 2 and got["ci95"] == [0.0, 1.0]
