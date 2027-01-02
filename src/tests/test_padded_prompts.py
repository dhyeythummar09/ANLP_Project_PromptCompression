"""Offline checks for the added-length test."""
import json

import pandas as pd

from src.analysis import padded_prompts as pp
from src.analysis.joint_deletion import delete_spans

TEXT = "Ann has 2 red and 3 green apples . How many apples ?"


def question(**changes):
    return {"uid": "gsm8k|1", "family": "f", "source_dataset": "gsm8k", "text": TEXT, "gold": "5", "padding_uid": "h",
            "prefix": "Paragraphs:\n[T] Some , odd  text.\n\nQuestion: ", "pool": [(10, 13), (20, 25)], "short_safe": [(10, 13)], **changes}


def test_padding_is_never_changed():
    q = question()
    assert pp.prompt(q, []) == q["prefix"] + TEXT
    assert pp.prompt(q, q["pool"]) == q["prefix"] + delete_spans(TEXT, q["pool"])


def test_questions_get_different_padding_and_keep_their_spans(tmp_path):
    row = lambda uid, kind, spans, ok=True: {"uid": uid, "family": uid, "source_dataset": "gsm8k", "kind": kind, "spans": json.dumps(spans), "correct": ok}
    pd.DataFrame([row("a", "original", []), row("a", "single", [[0, 3]]), row("a", "single", [[4, 7]], False), row("a", "all_safe", [[0, 3]]),
                  row("b", "original", []), row("c", "original", [], False)]).to_csv(tmp_path / "responses.csv", index=False)
    pd.DataFrame({"uid": list("abc"), "original_prompt": TEXT, "ground_truth_answer": "5"}).to_csv(tmp_path / "p.csv", index=False)
    hotpot = [{"uid": str(i), "question": f"Paragraphs:\n[T{i}] Question: trap.\n\nQuestion: Where?\nAnswer with a short phrase."} for i in range(4)]
    got = pp.load_questions(tmp_path, tmp_path / "p.csv", hotpot)
    assert [q["uid"] for q in got] == ["a", "b"] and got[0]["padding_uid"] != got[1]["padding_uid"]
    assert got[0]["pool"] == [(0, 3), (4, 7)] and got[0]["short_safe"] == [(0, 3)]
    assert got[0]["prefix"].endswith("trap.\n\nQuestion: ") and "Where" not in got[0]["prefix"]


def test_safe_alone_broken_together_is_counted():
    def reader(text, replicate):
        good = "red" in text or "green" in text
        return {"text": "Final Answer: " + ("5" if good else "4"), "status": "ok"}
    rows = pd.DataFrame(pp.run_question(reader, question()))
    kinds = rows.kind.value_counts().to_dict()
    assert kinds == {"single": 2, "matched_random": 3, "original": 1, "single_recheck": 1, "all_safe": 1, "all_safe_recheck": 1, "short_safe": 1}
    short = pd.DataFrame([{"uid": "gsm8k|1", "family": "f", "source_dataset": "gsm8k", "kind": "all_safe", "correct": True, "lenient": True}])
    got = pp.compare(rows, short, "correct")
    assert got["all_safe"]["rate"] == 1 and got["padded_minus_short"]["rate"] == 1 and got["padded_minus_short"]["first_only"] == 1
    assert got["same_words_padded_minus_short"]["rate"] == 0


def test_wrong_full_prompt_stops_early():
    rows = pp.run_question(lambda text, replicate: {"text": "Final Answer: 9", "status": "ok"}, question())
    assert len(rows) == 1


def test_leftovers_are_the_unfinished_questions(tmp_path):
    (tmp_path / "shard0of2/reader/cache").mkdir(parents=True)
    pd.DataFrame({"uid": ["a", "a"]}).to_csv(tmp_path / "shard0of2/responses.csv", index=False)
    (tmp_path / "shard0of2/reader/cache/k.json").write_text("{}")
    left, paid = pp.leftovers(tmp_path, [{"uid": "a"}, {"uid": "b"}])
    assert [q["uid"] for q in left] == ["b"] and [p.name for p in paid] == ["k.json"]
