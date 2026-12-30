"""The generous rule may forgive a missing letter, never a different or unclear answer."""
from src.analysis.grading_check import words_grade

Q = "Who won?\nOptions:\n(A) Mel finished last\n(B) Eve finished last\n(C) Eve finished first"
say = lambda text, gold="(A)": words_grade("Final Answer: " + text, gold, Q)


def test_missing_letter_is_forgiven_only_when_one_option_fits():
    assert say("Mel last") and say("(A) Mel last") and say("Mel last (A)") and say("(A)")
    assert not say("Mel last", "(B)")
    assert not say("Eve", "(B)")               # fits two options
    assert not say("(B) Mel last")             # the letter decides
    assert not say("Mel or Eve last") and not say("(A) or (B)") and not say("unknown")


def test_other_answer_types_keep_the_letter_rule():
    assert words_grade("Final Answer: Yes, you return", "Yes", "Do you return?")
    assert not words_grade("Final Answer: about four", "4", "How many?")
