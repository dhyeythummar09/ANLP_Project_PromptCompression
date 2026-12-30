"""Offline checks for the long-prompt joint-deletion test."""
import json
import random
from contextlib import contextmanager

import pandas as pd

from src.analysis import long_prompts as lp


def final(text):
    return "Final Answer: " + text


def test_grading_accepts_wording_but_not_another_answer():
    assert lp.grade(final("The New York City"), "New York").correct
    assert lp.grade(final("Beatles"), "The Beatles").exact
    assert not lp.grade(final("Jane Smith"), "John Smith").correct
    assert not lp.grade(final("12 May 1990"), "12 May 1991").correct
    assert not lp.grade("no idea", "Paris").correct


def test_kinder_check_accepts_only_contained_answers():
    assert lp.contains(final("Norodom Sihanouk"), "Prince of Cambodia Norodom Sihanouk")
    assert lp.contains(final("October 24, 1978"), "1978") and not lp.contains(final("Yakima, Washington"), "Mount Rainier, Washington")
    assert not lp.contains("nothing", "Paris")


def test_control_matches_the_amount_of_text():
    sentences = [[i * 100, i * 100 + 20 + i] for i in range(40)]
    chosen = lp.random_sentences(sentences, 400, random.Random(0))
    assert abs(sum(e - s for s, e in chosen) - 400) <= 8 and all(c in sentences for c in chosen)


def test_build_keeps_titles_and_question_out_of_the_spans(tmp_path, monkeypatch):
    row = {"id": "q", "type": "bridge", "answer": "Paris", "question": "Where?",
           "context": {"title": ["A", "B"], "sentences": [[f"First {i}." for i in range(15)], [f" Second  {i}." for i in range(15)]]}}
    (tmp_path / "rows_0.json").write_text(json.dumps({"rows": [{"row": row, "truncated_cells": []}]}))
    monkeypatch.setattr(lp, "QUESTIONS", tmp_path / "out" / "q.json")
    lp.build(tmp_path)
    q = json.loads((tmp_path / "out" / "q.json").read_text())[0]
    assert len(q["pool"]) == lp.POOL and len(q["sentences"]) == 30
    assert all(q["question"][s:e].startswith(("First", "Second")) and q["question"][s:e].endswith(".") for s, e in q["sentences"])
    left = lp.delete_spans(q["question"], q["sentences"])
    assert "[A]" in left and "[B]" in left and "Question: Where?" in left and "First" not in left


def test_control_gap_is_paired_by_question():
    row = lambda uid, kind, ok, draw=0: {"uid": uid, "family": uid, "kind": kind, "correct": ok, "draw": draw, "removed": 0.5}
    table = pd.DataFrame([row("a", "all_safe", True), row("a", "matched_random", False), row("a", "matched_random", True, 1),
                          row("b", "all_safe", False), row("b", "matched_random", False)])
    gap = lp.control_gap(table)
    assert gap["all_safe_failure_rate"] == 0.5 and gap["matched_random_failure_rate"] == 0.75 and gap["difference"] == 0.25


def test_full_run_and_report_with_a_fake_reader(tmp_path, monkeypatch):
    """The fake reader needs either copy of the fact: safe alone, broken together."""
    row = {"id": "q", "type": "bridge", "answer": "Paris", "question": "Where?",
           "context": {"title": ["A"], "sentences": [["It is Paris.", "Yes, Paris."] + [f"Filler {i}." for i in range(22)]]}}
    (tmp_path / "rows_0.json").write_text(json.dumps({"rows": [{"row": row, "truncated_cells": []}]}))
    monkeypatch.setattr(lp, "QUESTIONS", tmp_path / "q.json")
    lp.build(tmp_path)

    class Fake:
        def ask(self, text, replicate=None, retry_failed=False):
            return {"generation": {"text": final("Paris" if "Paris" in text else "Rome"), "status": "ok"}}

        def stop_on(self, answer):
            pass

    @contextmanager
    def opened(config):
        yield Fake()

    monkeypatch.setattr(lp, "open_reader", opened)
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"reader": {"model": {"name": "fake"}}}))
    lp.run(config, tmp_path / "run", "0/1", 1, 100, 400)
    monkeypatch.setattr(lp, "answers", lambda run, config: lambda text, replicate=None: Fake().ask(text)["generation"])
    lp.report(tmp_path / "run", config)
    got = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert got["right_without_paragraphs"] == 0 and got["right_with_paragraphs"] == 1
    assert got["main"]["single_failure_rate"] == 0 and got["main"]["all_safe"]["failure_rate"] == 1
    assert got["main"]["control"]["questions"] == 1 and got["exact_match_check"]["all_safe"]["failure_rate"] == 1
