"""v4: delete in small steps, rescoring what is left, until span-head risk runs out.

v3's word head decides WHAT goes next; its span head (unused by v3) decides WHEN
to stop. Variants share one deletion path per question:

    fixed         v3 itself: one scoring pass, one ratio for every question
    fixed_steps   rescore after each batch of deletions, same ratio for everyone
    cutoff        one scoring pass, stop at a summed-risk limit
    cutoff_steps  both (v4)

Risk limits are set so the MEAN retention equals a target ratio, so every variant
is compared at the same average token cost. Setting them uses no answers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, render, select_to_budget, words
from src.utils.artifacts import atomic_csv, atomic_json, file_hash

FLOOR = 0.30        # never delete below this share of the original tokens
STEP = 0.10         # share of the original words deleted between rescoring passes
RATIOS = (0.5, 0.75)


def deletion_path(text, scorer, counter, step=None):
    """States after each deleted word: (retained share, cumulative risk, text, word index)."""
    units = words(text)
    total, kept = counter(text), list(range(len(units)))
    batch = len(units) if step is None else max(1, round(step * len(units)))
    states, risk_spent, current = [(1.0, 0.0, text, None)], 0.0, text
    while len(kept) > 1:
        keep, risk = scorer(current)
        if len(keep) != len(kept):
            raise AssertionError("Rendered words no longer match the kept words")
        order = sorted(range(len(kept)), key=lambda i: (keep[i], i))[:batch]
        doomed = [(kept[i], float(risk[i])) for i in order]
        for unit, cost in doomed:
            if len(kept) == 1:
                break
            kept.remove(unit)
            risk_spent += cost
            current = render(text, units, kept)
            states.append((counter(current) / total, risk_spent, current, unit))
        if states[-1][0] < FLOOR:
            break
    return states


def at_ratio(states, ratio):
    """First state within the token ceiling."""
    return next((s for s in states if s[0] <= ratio), states[-1])


def fill(text, states, ratio, counter):
    """``at_ratio`` plus v3's refill: put back later-deleted words that still fit."""
    units, budget = words(text), int(ratio * counter(text))
    index = next(i for i, s in enumerate(states) if counter(s[2]) <= budget)
    kept = set(range(len(units)))
    order = [s[3] for s in states[1:index + 1]]
    kept.difference_update(order)
    output = states[index][2]
    for unit in reversed(order):
        candidate = render(text, units, kept | {unit})
        if counter(candidate) <= budget:
            kept.add(unit)
            output = candidate
    return output


def at_risk(states, limit):
    """Last state whose summed risk and retention are both still allowed."""
    chosen = states[0]
    for state in states[1:]:
        if state[1] > limit or state[0] < FLOOR:
            break
        chosen = state
    return chosen


def calibrate(paths, ratio, rounds=60):
    """Risk limit whose mean retention over ``paths`` matches ``ratio``."""
    low, high = 0.0, max(p[-1][1] for p in paths) + 1
    for _ in range(rounds):
        middle = (low + high) / 2
        if np.mean([at_risk(p, middle)[0] for p in paths]) > ratio:
            low = middle
        else:
            high = middle
    return high


def compress_all(questions, scorer, counter):
    """One row per question, variant and target ratio, plus the calibrated limits."""
    once = {q["uid"]: deletion_path(q["original_prompt"], scorer, counter) for q in questions}
    steps = {q["uid"]: deletion_path(q["original_prompt"], scorer, counter, STEP) for q in questions}
    limits = {name: {r: calibrate(list(paths.values()), r) for r in RATIOS}
              for name, paths in (("cutoff", once), ("cutoff_steps", steps))}
    rows = []
    for q in questions:
        uid, text = q["uid"], q["original_prompt"]
        keep, risk = scorer(text)
        for r in RATIOS:
            fixed = select_to_budget(text, keep, r, counter)
            starts = {s for s, _ in fixed.kept_ranges}
            spent = float(sum(x for x, (s, _, _) in zip(risk, words(text)) if s not in starts))
            chosen = {"fixed": (fixed.tokens / counter(text), spent, fixed.text),
                      "fixed_steps": at_ratio(steps[uid], r),
                      "cutoff": at_risk(once[uid], limits["cutoff"][r]),
                      "cutoff_steps": at_risk(steps[uid], limits["cutoff_steps"][r])}
            for method, (ratio, spent, output, *_) in chosen.items():
                rows.append({"uid": uid, "base_group_id": q["base_group_id"], "source_dataset": q["source_dataset"],
                             "method": method, "target_ratio": r, "actual_ratio": ratio, "risk_spent": spent,
                             "original_prompt": text, "compressed_prompt": output,
                             "ground_truth_answer": q["ground_truth_answer"]})
    return pd.DataFrame(rows), limits


def main():
    from src.v4.risk import Scorer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--uids", nargs="+", required=True, help="CSV files with a uid column naming the questions")
    ap.add_argument("--output-dir", default="outputs/v4_dev")
    args = ap.parse_args()
    wanted = set().union(*(pd.read_csv(p, usecols=["uid"]).uid for p in args.uids))
    problems = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str})
    questions = problems[problems.uid.isin(wanted)].to_dict("records")
    if len(questions) != len(wanted):
        raise ValueError("Some requested questions are missing from the problem table")
    table, limits = compress_all(questions, Scorer(args.model_dir), TokenCounter())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(table, out / "compressed.csv")
    atomic_json(out / "limits.json", {"limits": limits, "floor": FLOOR, "step": STEP, "questions": len(questions),
        "weights": file_hash(Path(args.model_dir) / "model.safetensors"), "problems": file_hash(args.problems)})
    print(json.dumps(limits, indent=2))
    print(table.groupby(["target_ratio", "method"]).actual_ratio.describe()[["mean", "min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
