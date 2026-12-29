"""Does rescoring, or a per-question budget, beat v3 at the same average cost?

Fixed before any reader answer was seen:
  * 1B: fixed_steps minus fixed at .50 (primary) and .75, paired, family-clustered.
  * Budget rules pick one of v3's budgets per question. Each is compared with the
    fixed-budget curve (linear between budgets) at the SAME mean tokens kept,
    at target means of .50 (primary) and .60.
Rules: risk_sum and keep_max use one label-free threshold; learned predicts
success from joint features, out of family; task_rate knows only the task name
(out of family) and shows how much is just task identity; oracle sees the
answers and bounds what any rule could gain.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, select_to_budget, words
from src.utils.artifacts import atomic_json
from src.utils.statistics import cluster_ci
from src.v4.collect import FIXED
from src.v4.risk import FEATURE_SETS, Scorer, classifier, features

TARGETS = (0.5, 0.6)


def allocate(value, cost, target):
    """Per question, the budget maximising value - price*cost; price set by the mean cost."""
    low, high = 0.0, 1e4
    for _ in range(80):
        price = (low + high) / 2
        pick = np.argmax(value - price * cost, axis=1)
        if cost[np.arange(len(cost)), pick].mean() > target:
            low = price
        else:
            high = price
    # Questions tied at the final price: upgrade them one by one while the budget allows.
    rows, pick, dearer = np.arange(len(cost)), np.argmax(value - high * cost, axis=1), np.argmax(value - low * cost, axis=1)
    spare = target * len(cost) - cost[rows, pick].sum()
    for i in rows[dearer != pick]:
        extra = cost[i, dearer[i]] - cost[i, pick[i]]
        if extra <= spare:
            pick[i], spare = dearer[i], spare - extra
    return pick


def threshold(amount, target_cost, cost):
    """Smallest budget whose spent ``amount`` stays under one shared limit."""
    best = None
    for limit in np.unique(amount):
        allowed = amount <= limit
        pick = np.where(allowed.any(1), allowed.argmax(1), amount.shape[1] - 1)
        mean = cost[np.arange(len(cost)), pick].mean()
        if mean <= target_cost:
            return pick
        best = pick
    return best


def cross_fit(long, columns, folds=5, repeats=5):
    from sklearn.model_selection import GroupKFold
    total = np.zeros(len(long))
    for seed in range(repeats):
        for fit, held in GroupKFold(folds, shuffle=True, random_state=seed).split(long, groups=long.uid):
            total[held] += classifier().fit(long.iloc[fit][columns], long.correct.iloc[fit]).predict_proba(
                long.iloc[held][columns])[:, 1]
    return total / repeats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("outputs/v4_curve_dev"))
    ap.add_argument("--model-dir", required=True)
    args = ap.parse_args()
    answers = pd.concat([pd.read_csv(p) for p in sorted(args.run.glob("shard*/responses.csv"))], ignore_index=True)
    table = pd.read_csv(args.run / "compressed.csv", keep_default_na=False)
    if len(answers) != len(table) or answers.duplicated(["uid", "method", "target_ratio"]).any():
        raise ValueError(f"Incomplete run: {len(answers)} of {len(table)} answers")
    answers["correct"] = answers.correct.astype(int)
    wide = answers.pivot(index="uid", columns=["method", "target_ratio"], values="correct")
    kept = answers.pivot(index="uid", columns=["method", "target_ratio"], values="actual_ratio")
    family = answers.drop_duplicates("uid").set_index("uid").loc[wide.index]
    groups = family.base_group_id.to_numpy()
    report = {"questions": len(wide), "accuracy": {f"{m}@{r}": float(wide[m, r].mean()) for m, r in wide.columns},
              "by_task": {f"{m}@{r}": wide[m, r].groupby(family.source_dataset).mean().round(3).to_dict() for m, r in wide.columns}}
    report["steps_minus_fixed"] = {}
    for r in (0.5, 0.75):
        delta = (wide["fixed_steps", r] - wide["fixed", r]).to_numpy()
        report["steps_minus_fixed"][str(r)] = {"difference": float(delta.mean()), "ci95": list(cluster_ci(delta, groups)),
                                               "steps_only": int((delta > 0).sum()), "fixed_only": int((delta < 0).sum())}
    scorer, counter = Scorer(args.model_dir), TokenCounter()
    text = table.drop_duplicates("uid").set_index("uid").original_prompt
    rows = []
    for uid in wide.index:
        keep, risk = scorer(text[uid])
        for r in FIXED:
            starts = {s for s, _ in select_to_budget(text[uid], keep, r, counter).kept_ranges}
            gone = [[s, e] for s, e, _ in words(text[uid]) if s not in starts]
            rows.append({"uid": uid, "ratio": r, "correct": wide.loc[uid, ("fixed", r)], **features(text[uid], gone, keep, risk)})
    long = pd.DataFrame(rows)
    task = pd.get_dummies(family.source_dataset).astype(float)
    long = long.join(task, on="uid")
    long["log_ratio"] = np.log(long.ratio)
    shape = (len(wide), len(FIXED))
    correct = long.correct.to_numpy().reshape(shape)
    cost = kept["fixed"][list(FIXED)].to_numpy()
    value = {"learned": cross_fit(long, FEATURE_SETS["all"]).reshape(shape),
             "task_rate": cross_fit(long, [*task.columns, "log_ratio"]).reshape(shape), "oracle": correct.astype(float)}
    curve_cost, curve = cost.mean(0), correct
    report["budget_rules"] = {}
    for target in TARGETS:
        picks = {name: allocate(v, cost, target) for name, v in value.items()}
        for name in ("risk_sum", "keep_max"):
            picks[name] = threshold(long[name].to_numpy().reshape(shape), target, cost)
        block = report["budget_rules"][str(target)] = {}
        for name, pick in picks.items():
            index = np.arange(len(pick))
            mean = float(cost[index, pick].mean())
            weights = np.array([np.interp(mean, curve_cost, unit) for unit in np.eye(len(FIXED))])
            delta = correct[index, pick] - curve @ weights
            block[name] = {"mean_kept": mean, "accuracy": float(correct[index, pick].mean()),
                           "fixed_at_same_cost": float((curve @ weights).mean()), "difference": float(delta.mean()),
                           "ci95": list(cluster_ci(delta, groups)),
                           "picks": {str(r): int((pick == i).sum()) for i, r in enumerate(FIXED)}}
    atomic_json(args.run / "report.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
