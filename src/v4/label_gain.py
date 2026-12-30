"""Does training on the criticality labels help at another budget? Part 1 of docs/paper_last_runs_plan.md.

    python -m src.v4.label_gain build --seeds seeds.csv --output-dir outputs/readers/deepseek/labels75
    python -m src.v4.collect read --output-dir outputs/readers/deepseek/labels75 --config <reader.json> --shard 0/4
    python -m src.v4.label_gain report --seeds seeds.csv --output-dir outputs/readers/deepseek/labels75
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.artifacts import atomic_csv, atomic_json
from src.v4.final_test import SEEDS, compare


def load(paths):
    table = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={"ground_truth_answer": str}) for p in paths], ignore_index=True)
    if table.duplicated(["uid", "method"]).any() or table.target_ratio.nunique() != 1:
        raise ValueError("Expected one budget and one row per question and model")
    return table


def differing(table):
    """Rows whose text differs between the two models of the same seed."""
    text = table.pivot(index="uid", columns="method", values="compressed_prompt")
    keep = pd.Series(False, index=table.index)
    for seed in SEEDS:
        pair = [f"teacher_only_s{seed}", f"teacher_cf_s{seed}"]
        changed = text.index[text[pair[0]] != text[pair[1]]]
        keep |= table.method.isin(pair) & table.uid.isin(changed)
    return table[keep]


def gains(table, answers):
    """Labels minus teacher-only per question and seed; identical texts score zero."""
    asked = differing(table)
    keys = set(zip(asked.uid, asked.method))
    if set(zip(answers.uid, answers.method)) != keys or len(answers) != len(keys):
        raise ValueError(f"Incomplete: {len(answers)} of {len(keys)} answers")
    right = answers.assign(correct=answers.correct.astype(float)).pivot(index="uid", columns="method", values="correct")
    right = right.reindex(index=sorted(table.uid.unique()), columns=sorted(table.method.unique()))
    return {s: (right[f"teacher_cf_s{s}"] - right[f"teacher_only_s{s}"]).fillna(0.0) for s in SEEDS}


def report(table, out):
    answers = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*/responses.csv"))], ignore_index=True)
    gap = gains(table, answers)
    groups = table.drop_duplicates("uid").set_index("uid").base_group_id.loc[gap[SEEDS[0]].index].to_numpy()
    result = {"questions": len(groups), "kept": float(table.actual_ratio.mean()), "asked": len(answers),
              "not_ok": int((answers.status != "ok").sum()),
              "labels_minus_teacher_only": {
                  "mean_of_seeds": compare(np.mean([gap[s].to_numpy() for s in SEEDS], axis=0), groups),
                  "by_seed": {str(s): compare(gap[s].to_numpy(), groups) for s in SEEDS}},
              "pairs": {str(s): {"differ": int((differing(table).method == f"teacher_cf_s{s}").sum()),
                                 "labels_only_right": int((gap[s] > 0).sum()),
                                 "teacher_only_right": int((gap[s] < 0).sum())} for s in SEEDS}}
    atomic_json(out / "summary.json", result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "report"])
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    table = load(args.seeds)
    if args.stage == "report":
        return report(table, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    part = differing(table)
    atomic_csv(part, args.output_dir / "compressed.csv")
    print(len(part), "prompts,", part.compressed_prompt.nunique(), "unique,", part.uid.nunique(), "questions")


if __name__ == "__main__":
    main()
