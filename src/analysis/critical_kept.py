"""Does V2's prompt work when it keeps every critical span?

Added on 31 December 2026, after the results. V2 keeps more critical spans than LLMLingua-2 but answers
fewer questions. Here we look only at questions the reader answers in full and that have a critical span,
and split the compressed prompts by whether every critical span survived.
  Nemotron   V2 as in the paper, strict grade and the most generous one (its raw answers are saved)
  Qwen       V2 with single words, strict grade only (the spans version has no per-question file)
Answers without a usable final answer count as failures, as everywhere in the paper.

    python -m src.analysis.critical_kept
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.grading_check import words_grade
from src.utils.artifacts import atomic_json

PROMPTS = Path("outputs/final_eval/compressed.csv")
NEMOTRON = Path("outputs/followup_v3_20261028/unseen_reader/nemotron_full_20261029/responses.csv")
QWEN = Path("results/followup/components_qwen/per_question.csv")
KEYS = ["uid", "method", "target_ratio"]


def rate(failed, families, draws=10_000, seed=0):
    """Failure rate with a 95% bootstrap over question families."""
    table = pd.DataFrame({"f": np.asarray(failed, float), "g": np.asarray(families)}).groupby("g").f.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(table), (draws, len(table)))
    boot = table[pick].sum(axis=1)
    return {"failed": int(table[:, 0].sum()), "questions": int(table[:, 1].sum()), "families": len(table),
            "rate": float(table[:, 0].sum() / table[:, 1].sum()),
            "ci95": [float(v) for v in np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])]}


def split(prompts, answers, method, ratio, right="right"):
    """Failure rates when every critical span is kept and when at least one is lost."""
    full = answers[answers.method == "none"].set_index("uid")[right]
    part = prompts[(prompts.method == method) & (prompts.target_ratio == ratio)]
    table = part.merge(answers[[*KEYS, right]], on=KEYS, validate="1:1")
    if len(table) != len(part):
        raise ValueError(f"{method}@{ratio}: {len(table)} of {len(part)} answers")
    table = table[table.uid.map(full).astype(bool) & (table.crit_total > 0)]
    kept = table.crit_kept == table.crit_total
    return {name: rate(~t[right].astype(bool), t.base_group_id) for name, t in (("all_kept", table[kept]), ("some_lost", table[~kept]))}


def main():
    prompts = pd.read_csv(PROMPTS, low_memory=False, keep_default_na=False, na_values=[""], dtype={"ground_truth_answer": str})
    nemotron = pd.read_csv(NEMOTRON, low_memory=False, dtype={"ground_truth_answer": str})
    nemotron["right"] = nemotron.correct.eq(True) | nemotron.correct.astype(str).str.lower().isin(["true", "1", "1.0"])
    question = prompts.drop_duplicates("uid").set_index("uid").original_prompt
    raw = "response" if "response" in nemotron else "raw_response"
    nemotron["right_words"] = [bool(r or (isinstance(t, str) and words_grade(t, y, question[u])))
                               for r, t, y, u in zip(nemotron.right, nemotron[raw], nemotron.ground_truth_answer, nemotron.uid)]
    qwen = pd.read_csv(QWEN)
    qwen["right"] = qwen.correct.astype(str).str.lower().eq("true")
    result = {"accuracy_nemotron": {f"{m}@{r}": float(v) for (m, r), v in nemotron.groupby(["method", "target_ratio"]).right.mean().items()},
              "accuracy_nemotron_words": {f"{m}@{r}": float(v) for (m, r), v in nemotron.groupby(["method", "target_ratio"]).right_words.mean().items()}}
    for ratio in (0.5, 0.75):
        result[f"nemotron_v2@{ratio}"] = split(prompts, nemotron, "grouped_hybrid", ratio)
        result[f"nemotron_v2_words@{ratio}"] = split(prompts, nemotron, "grouped_hybrid", ratio, "right_words")
        result[f"nemotron_llmlingua2@{ratio}"] = split(prompts, nemotron, "llmlingua2_budgeted", ratio)
        result[f"nemotron_llmlingua2_words@{ratio}"] = split(prompts, nemotron, "llmlingua2_budgeted", ratio, "right_words")
        result[f"qwen_single_words@{ratio}"] = split(prompts, qwen, "ours", ratio)
    atomic_json(Path("results/paper/critical_kept.json"), result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
