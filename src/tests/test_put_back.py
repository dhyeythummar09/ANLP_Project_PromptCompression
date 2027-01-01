"""Offline checks for the put-one-back test."""
import random

import pandas as pd

from src.analysis.put_back import broken_sets, kind_of, smallest_breaking_set


def test_smallest_set_finds_the_fact_and_its_backup():
    spans = [(i, i + 1) for i in range(10)]
    right = lambda deleted: not {(2, 3), (7, 8)} <= set(deleted)  # wrong only when both copies are gone
    for seed in range(5):
        assert sorted(smallest_breaking_set(spans, right, random.Random(seed))) == [(2, 3), (7, 8)]


def test_smallest_set_is_large_when_damage_is_general():
    spans = [(i, i + 1) for i in range(10)]
    assert len(smallest_breaking_set(spans, lambda deleted: len(deleted) < 8, random.Random(0))) == 8


def test_reading_and_only_repeated_failures_count():
    assert [kind_of(n, 12) for n in (0, 1, 3, 5, 7)] == ["spread out", "specific facts", "specific facts", "mixed", "general damage"]
    row = lambda uid, kind, ok: {"uid": uid, "kind": kind, "correct": ok, "spans": "[[0, 1], [2, 3]]"}
    joint = pd.DataFrame([row("a", "all_safe", False), row("a", "all_safe_recheck", False), row("b", "all_safe", False),
                          row("b", "all_safe_recheck", True), row("c", "all_safe", True)])
    assert broken_sets(joint) == {"a": [(0, 1), (2, 3)]}
