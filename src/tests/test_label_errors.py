"""API errors must be recognised as errors, and real wrong answers must stay."""
import pandas as pd

from src.analysis.label_errors import ERROR, effect


def test_only_error_messages_are_removed():
    row = lambda span, reader, text, ok: {"span_id": span, "labeling_model": reader, "model_answer_perturbed": text,
                                          "is_correct_perturbed": ok, "vote_status": "valid", "span_category": "number"}
    votes = pd.DataFrame([row("s", "a", ERROR + ".", False), row("s", "b", "Final Answer: 3", False), row("s", "c", "Final Answer: 4", True),
                          row("t", "a", ERROR + ".", False), row("t", "b", "Final Answer: 4", True)])
    result = effect(votes)
    assert result["eligible_errors"] == result["counted_critical"] == 2
    assert result["reliable_spans"] == {"before": 2, "after": 1}   # t keeps one reader only
    assert result["majority_labels_changed"] == 1                  # s: 2 of 3 critical, then 1 of 2
