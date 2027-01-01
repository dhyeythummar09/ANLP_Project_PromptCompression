"""Offline joint-deletion checks with a fake reader; no API calls or weights."""
import tempfile
import unittest

import pandas as pd

from src.analysis import joint_deletion as jd
from src.inference.client import ModelResponse
from src.v3.reader import open_reader

WORDS = [f"w{i}" for i in range(20)]
QUESTION = "Count: " + " ".join(WORDS) + "."


def votes():
    rows = []
    for word in WORDS[:10]:
        start = QUESTION.index(word + " ")
        rows.append({"example_id": "q1", "source_dataset": "gsm8k", "original_prompt": QUESTION,
                     "ground_truth_answer": "7", "base_group_id": "f1", "span_start": start,
                     "span_end": start + len(word), "span_category": "number",
                     "agreement_score": 0, "n_models_labeled": 3})
    return pd.DataFrame(rows)


class Fake:
    """Correct unless four or more words are gone: a pure accumulation effect."""
    attempts = 0

    def generate(self, prompt):
        self.attempts += 1
        kept = sum(f" {w} " in prompt or f" {w}." in prompt for w in WORDS)
        answer = "7" if kept > len(WORDS) - 4 else "0"
        return ModelResponse(text="Final Answer: " + answer, served_model="m",
                             usage={"prompt_tokens": 1, "completion_tokens": 1})


class JointDeletionTests(unittest.TestCase):
    def test_delete_spans_keeps_order_and_punctuation(self):
        self.assertEqual(jd.delete_spans("a bb ccc.", [(2, 4), (5, 8)]), "a.")

    def test_links(self):
        text = "It is not red. Bob is not tall, he is short."
        first, second = text.index("not"), text.rindex("not")
        tall, short, red = text.index("tall"), text.index("short"), text.index("red.")
        self.assertEqual(jd.link(text, (first, first + 3), (second, second + 3)), "repeat")
        self.assertEqual(jd.link(text, (tall, tall + 4), (short, short + 5)), "sentence")
        self.assertEqual(jd.link(text, (first, first + 3), (tall, tall + 4)), "none")
        self.assertEqual(jd.link(text, (red, red + 4), (tall, tall + 4)), "none")

    def test_excluded_families_are_skipped(self):
        self.assertEqual(jd.select_questions(votes(), None, 5, 8, 16, seed=1, exclude={"f1"}), [])

    def test_accumulated_failures_are_measured(self):
        questions = jd.select_questions(votes(), None, 5, 8, 16, seed=1)
        self.assertEqual(len(questions), 1)
        with tempfile.TemporaryDirectory() as tmp:
            config = {"output_dir": tmp, "project_root": ".", "reader": {
                "model": {"name": "m", "base_url": "http://unused", "max_tokens": 8, "max_attempts": 1},
                "allowed_served_models": ["m"], "limit_inr": 10,
                "guard_input_inr_per_million": 1, "guard_output_inr_per_million": 1}}
            client = Fake()
            with open_reader(config, client) as reader:
                rows = jd.run_question(reader, questions[0], draws=3, seed=1)
        report = jd.summarize(pd.DataFrame(rows))
        self.assertEqual(report["noise_floor"], 0)
        self.assertEqual(report["by_k"][2]["failure_rate"], 0)
        self.assertEqual(report["by_k"][4]["failure_rate"], 1)
        self.assertEqual(report["by_k"][8]["reproducible_failure_rate"], 1)
        self.assertEqual(report["all_safe"]["failure_rate"], 1)
        self.assertEqual(report["sentence"]["failure_rate"], 0)
        self.assertEqual(report["linked_minus_random_pairs"]["any"]["difference"], 0)
        self.assertEqual(list(report["by_answer_format"]), ["numeric"])
        self.assertLessEqual(client.attempts, jd.planned_calls(questions, 3))


if __name__ == "__main__":
    unittest.main()
