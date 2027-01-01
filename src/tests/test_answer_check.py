"""The kinder grade must forgive wording, never a different answer."""
import pytest

from src.analysis.answer_check import kind_grade

OPTIONS = "Who?\nOptions:\n(A) Ann finished first\n(B) Mel finished second"


@pytest.mark.parametrize("answer, gold, question, right", [
    ("Yes, you return to the starting point.", "Yes", "", True), ("No, you do not.", "Yes", "", False),
    ("12 pizza pieces left (48 eaten so far)", "12", "", True), ("112 pieces left (12 eaten)", "12", "", False),
    ("1/2 of the pieces (6 left)", "1", "", False), ("Cannot be determined; total = 14", "14", "", False),
    ("(B) Mel finished", "(B)", OPTIONS, True), ("(A) Mel finished", "(B)", OPTIONS, False), ("left", "No", "", False)])
def test_kind_grade(answer, gold, question, right):
    assert kind_grade("Final Answer: " + answer, gold, question) is right


def test_a_hedge_is_not_an_answer():
    for text, gold in (("(A) or (B)", "(A)"), ("(A), possibly (B)", "(A)"), ("10 or 12", "10"), ("Yes or no", "Yes")):
        assert not kind_grade("Final Answer: " + text, gold, "Q (A) one (B) two")
