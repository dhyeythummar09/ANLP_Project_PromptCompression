"""Offline checks for the labels-versus-teacher comparison at another budget."""
import pandas as pd
import pytest

from src.v4.final_test import SEEDS
from src.v4.label_gain import differing, gains


def make():
    rows = []
    for uid in ("a", "b"):
        for s in SEEDS:
            for arm in ("teacher_only", "teacher_cf"):
                changed = uid == "a" and s == 42 and arm == "teacher_cf"
                rows.append({"uid": uid, "base_group_id": uid, "method": f"{arm}_s{s}", "target_ratio": 0.75,
                             "compressed_prompt": "changed" if changed else "same"})
    return pd.DataFrame(rows)


def test_only_differing_pairs_are_asked_and_the_rest_score_zero():
    table = make()
    asked = differing(table)
    assert set(zip(asked.uid, asked.method)) == {("a", "teacher_only_s42"), ("a", "teacher_cf_s42")}
    gap = gains(table, asked.assign(correct=asked.method == "teacher_cf_s42"))
    assert gap[42].to_dict() == {"a": 1.0, "b": 0.0} and gap[43].sum() == 0


def test_missing_answers_are_not_scored_as_zero():
    table = make()
    asked = differing(table)
    with pytest.raises(ValueError, match="Incomplete"):
        gains(table, asked.assign(correct=True).iloc[:1])
