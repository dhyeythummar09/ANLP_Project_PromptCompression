"""Offline checks for the group check on joint deletions."""
import argparse
import json
import random
from contextlib import contextmanager

import pandas as pd

from src.analysis import group_check as gc

SPANS = [(i, i + 1) for i in range(12)]


def test_search_returns_only_the_pieces_that_are_needed():
    for needed in ([3], [3, 8], [0, 5, 11]):
        for seed in range(20):
            asked = []

            def right(deleted):
                asked.append(tuple(deleted))
                return not set(deleted) & {SPANS[i] for i in needed}

            back = gc.needed_back(SPANS, right, random.Random(seed))
            assert sorted(back) == [SPANS[i] for i in needed]
            assert len(asked) <= 5 * len(needed)


def test_search_ends_on_a_checked_right_prompt_when_either_copy_is_enough():
    for seed in range(20):
        verdict = {}

        def right(deleted):
            verdict[tuple(deleted)] = not {(2, 3), (7, 8)} <= set(deleted)
            return verdict[tuple(deleted)]

        back = gc.needed_back(SPANS, right, random.Random(seed))
        assert len(back) == 1 and verdict[tuple(s for s in SPANS if s not in back)]


def test_unchecked_return_is_never_smaller():
    spans = [(0, 5), (10, 30), (40, 42), (50, 53), (60, 80)]
    for seed in range(20):
        for back in ([(0, 5)], [(10, 30)], [(0, 5), (40, 42)]):
            draws = gc.unchecked_back(spans, back, random.Random(seed))
            assert draws and all(len(d) >= len(back) for d in draws)
            assert all(sum(e - s for s, e in d) >= sum(e - s for s, e in back) for d in draws)


def make_run(folder, text, questions):
    rows = []
    for uid, correct in questions.items():
        spans = [[text.index(w), text.index(w) + len(w)] for w in ("eight", "eighth", "blue", "green")]
        base = {"uid": uid, "family": uid, "source_dataset": "x"}
        rows += [{**base, "kind": "original", "correct": True, "spans": "[]"},
                 {**base, "kind": "all_safe", "correct": correct, "spans": json.dumps(spans)}]
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "responses.csv", index=False)


def test_whole_run_with_a_fake_reader(tmp_path, monkeypatch):
    """Both readers need one of two copies of a fact, so the check must carry over."""
    text = "A cake has eight parts, blue icing, green plates and she ate one eighth?"
    text = text.replace("one eighth", "an eighth").replace("has eight parts", "has eight parts")
    a, b = tmp_path / "a" / "joint", tmp_path / "b" / "joint"
    for run in (a, b):
        make_run(run, text, {"q1": False, "q2": False, "q3": True})
    # q3 is never asked again: identical prompts reuse the saved answer.
    problems = pd.DataFrame([{"uid": u, "original_prompt": text, "ground_truth_answer": "8"} for u in ("q1", "q2", "q3")])
    problems.to_csv(tmp_path / "problems.csv", index=False)
    (tmp_path / "reader.json").write_text(json.dumps({"reader": {"model": {"name": "fake"}}}))
    asked = []

    @contextmanager
    def fake(_):
        yield None

    def answer(_, prompt):
        asked.append(prompt)
        return {"generation": {"text": "Final Answer: " + ("8" if "eight" in prompt else "3"), "status": "ok"}}

    monkeypatch.setattr(gc, "open_reader", fake)
    monkeypatch.setattr(gc, "ask_patiently", answer)
    problems = problems.set_index("uid")
    for owner, other in ((a, b), (b, a)):
        args = argparse.Namespace(owner=owner, other=other, config=tmp_path / "reader.json", shard="0/1", limit_inr=1)
        gc.search(args, problems)
        gc.transfer(args, problems)
    gc.report([a, b], tmp_path / "out.json", problems)
    result = json.loads((tmp_path / "out.json").read_text())["pooled"]
    assert result["prompts"] == 4 and result["failure_rate"]["checked"]["rate"] == 0
    assert result["failure_rate"]["all_safe"]["rate"] == 1 and 0 < result["failure_rate"]["unchecked"]["rate"] < 1
    assert result["text_removed"]["checked"] >= result["text_removed"]["unchecked"]
    assert abs(result["over_all_prompts"]["before"]["rate"] - 2 / 3) < 1e-9 and result["over_all_prompts"]["after"]["rate"] == 0


def test_deleting_part_of_an_answer_option_is_noticed():
    question = "It is red.\nOptions:\n- Yes\n- No"
    assert gc.touches_options([(question.index("Yes"), question.index("Yes") + 3)], question)
    assert not gc.touches_options([(0, 5)], question) and not gc.touches_options([(0, 5)], "How many?")
