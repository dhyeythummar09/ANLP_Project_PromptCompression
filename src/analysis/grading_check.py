"""Do the compressor comparisons depend on how strictly answers are graded?

Added on 30 December 2026, after seeing that DeepSeek writes "(C) blue book rightmost" where the
option says "is the rightmost", which the strict grader rejects. The strict grade stays the main one.
  strict   the project's grader
  letter   also accepts an answer that starts with the right letter, yes/no or number
  words    also accepts an answer without a letter whose words all occur in one option only
           (compression can delete the "(A)" labels). The most generous rule: it was written after the results.

    python -m src.analysis.grading_check
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.answer_check import answers, kind_grade
from src.utils.answer_matching import _options, extract_final_answer, grade_answer
from src.utils.artifacts import atomic_json
from src.v4.final_test import CURVES, SEEDS, compare

RULES = ("strict", "letter", "words")
SMALL = {"the", "is", "are", "a", "an", "and", "to", "of", "in", "from"}


def content(text):
    return set(re.findall(r"[a-z0-9]+", text.lower().replace("motorcyle", "motorcycle"))) - SMALL


def words_grade(output, gold, question):
    if kind_grade(output, gold, question):
        return True
    if grade_answer(output, gold, question).status == "ok" or not re.fullmatch(r"\([A-Z]\)", gold):
        return False
    answer = extract_final_answer(output) or ""
    letters = re.findall(r"\(([A-Z])\)", answer)
    if letters:
        return letters == [gold[1]]
    said = content(answer)
    return bool(said) and [k for k, text in _options(question).items() if said <= content(text)] == [gold[1]]


def graded(run, config):
    """Every saved answer of a run, regraded under the three rules."""
    find, keys = answers(run, config), ["uid", "method", "target_ratio"]
    prompts = pd.read_csv(run / "compressed.csv", keep_default_na=False, dtype={"ground_truth_answer": str})
    saved = pd.concat([pd.read_csv(p) for p in sorted(run.glob("shard*/responses.csv"))]).drop_duplicates(keys)
    table = saved.merge(prompts[[*keys, "original_prompt", "compressed_prompt", "ground_truth_answer"]], on=keys, validate="1:1")
    if len(table) != len(prompts):
        raise ValueError(f"{run}: {len(table)} of {len(prompts)} answers")
    got = [find(p) for p in table.compressed_prompt]
    table["strict"] = table.correct.astype(bool)
    for rule, grade in (("letter", kind_grade), ("words", words_grade)):
        table[rule] = [bool(g["status"] == "ok" and grade(g["text"], y, q))
                       for g, y, q in zip(got, table.ground_truth_answer, table.original_prompt)]
    return table


def label_gain(right, ratio, families):
    gaps = [(right[f"teacher_cf_s{s}", ratio] - right[f"teacher_only_s{s}", ratio]).fillna(0.0) for s in SEEDS]
    return compare(np.mean(gaps, axis=0), families)


def main():
    test = graded(Path("outputs/paper_test"), "src/v3/configs/student.json")
    more = graded(Path("outputs/readers/deepseek/labels75"), "src/v3/configs/reader_deepseek.json")
    family = test.drop_duplicates("uid").set_index("uid").base_group_id
    keys = ["method", "target_ratio"]
    kept = test.pivot(index="uid", columns=keys, values="actual_ratio")
    # LLMLingua-2 with our budget chooser: its .40 answers and the picks come from src.v4.type_only and after_test.
    extra = graded(Path("outputs/paper_lingua_budget"), "src/v3/configs/student.json")
    curve = pd.concat([extra[extra.uid.isin(set(test.uid))], test[test.method == "llmlingua2"]])
    picks = pd.read_csv("outputs/paper_lingua_budget/picks.csv")
    result = {}
    for rule in RULES:
        right = test.pivot(index="uid", columns=keys, values=rule).astype(float)
        groups = family.loc[right.index].to_numpy()

        def at_cost(method, mean):
            ratios = list(CURVES[method])
            cost = kept[method][ratios].mean().to_numpy()
            return right[method][ratios].to_numpy() @ np.array([np.interp(mean, cost, unit) for unit in np.eye(len(ratios))])
        block = {"accuracy": {f"{m}@{r}": round(float(v), 4) for (m, r), v in right.mean().items()}}
        for ratio in (0.5, 0.6):
            mean = kept["v4", ratio].mean()
            for base in ("fixed", "llmlingua2"):
                block[f"v4_minus_{base}@{ratio}"] = compare(right["v4", ratio].to_numpy() - at_cost(base, mean), groups)
        for ratio in (0.5, 0.6, 0.75):
            block[f"fixed_minus_llmlingua2@{ratio}"] = compare((right["fixed", ratio] - right["llmlingua2", ratio]).to_numpy(), groups)
        # Added on 31 December 2026: V3 read off its own curve at LLMLingua-2's cost, and V4 without its two best tasks.
        for ratio in (0.5, 0.6, 0.75):
            same = at_cost("fixed", kept["llmlingua2", ratio].mean())
            block[f"fixed_minus_llmlingua2_same_cost@{ratio}"] = compare(same - right["llmlingua2", ratio].to_numpy(), groups)
        rest = ~right.index.str.contains("object_counting|tracking_shuffled")
        ratios = list(CURVES["fixed"])
        for ratio in (0.5, 0.6):
            cost = kept["fixed"][ratios][rest].mean().to_numpy()
            mean = kept["v4", ratio][rest].mean()
            weights = np.array([np.interp(mean, cost, unit) for unit in np.eye(len(ratios))])
            block[f"v4_minus_fixed_without_counting_tracking@{ratio}"] = compare(
                right["v4", ratio].to_numpy()[rest] - right["fixed"][ratios].to_numpy()[rest] @ weights, groups[rest])
            block[f"v4_net_extra_correct@{ratio}"] = {
                "all": int((right["v4", ratio] - right["fixed", ratio]).sum()),
                "counting_and_tracking": int((right["v4", ratio] - right["fixed", ratio])[~rest].sum())}
        block["labels_minus_teacher_only@0.5"] = label_gain(right, 0.5, groups)
        other = more.pivot(index="uid", columns=keys, values=rule).astype(float).reindex(right.index)
        block["labels_minus_teacher_only@0.75_deepseek"] = label_gain(other, 0.75, groups)
        wide = curve.pivot(index="uid", columns="target_ratio", values=rule).astype(float).loc[right.index]
        share = curve.pivot(index="uid", columns="target_ratio", values="actual_ratio").loc[right.index]
        for target, part in picks[picks.method == "llmlingua2"].groupby("target_ratio"):
            place = wide.columns.get_indexer(part.set_index("uid").chosen_ratio.loc[right.index])
            row = np.arange(len(right))
            got, mean = wide.to_numpy()[row, place], share.to_numpy()[row, place].mean()
            weights = np.array([np.interp(mean, share.mean().to_numpy(), unit) for unit in np.eye(share.shape[1])])
            block["accuracy"][f"llmlingua2_budget@{target}"] = round(float(got.mean()), 4)
            block[f"llmlingua2_budget_minus_fixed@{target}"] = compare(got - wide.to_numpy() @ weights, groups)
        result[rule] = block
    atomic_json(Path("results/paper/grading_check.json"), result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
