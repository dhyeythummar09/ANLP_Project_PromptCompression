"""The frozen v4 budget chooser: how much of THIS question should v3 keep?

A logistic model predicts whether the reader still answers correctly at each of
v3's budgets; a fixed price per token kept then picks one budget per question.
Fitted once on the 150 development questions and stored as plain numbers.

    python -m src.v4.budget fit --model-dir <v3>
    python -m src.v4.budget apply --model-dir <v3> --problems data/processed/paper_20261229/test.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, select_to_budget, words
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash
from src.v4.collect import FIXED
from src.v4.risk import FEATURE_SETS, Scorer, features

COLUMNS = FEATURE_SETS["all"]
TARGETS = (0.5, 0.6)


def budget_rows(text, scorer, counter):
    """Joint features, output and true cost of v3 at every candidate budget."""
    keep, risk = scorer(text)
    rows = []
    for ratio in FIXED:
        chosen = select_to_budget(text, keep, ratio, counter)
        starts = {s for s, _ in chosen.kept_ranges}
        gone = [[s, e] for s, e, _ in words(text) if s not in starts]
        rows.append({"ratio": ratio, "cost": chosen.tokens / counter(text), "output": chosen.text,
                     **features(text, gone, keep, risk)})
    return rows


def predict(model, rows):
    x = (pd.DataFrame(rows)[model["columns"]].to_numpy(float) - model["mean"]) / model["scale"]
    return 1 / (1 + np.exp(-(x @ np.array(model["coef"]) + model["intercept"])))


def price_for(value, cost, target, rounds=80):
    """Smallest price per token kept at which the mean cost is within target."""
    low, high, index = 0.0, 1e3, np.arange(len(cost))
    for _ in range(rounds):
        middle = (low + high) / 2
        if cost[index, np.argmax(value - middle * cost, axis=1)].mean() > target:
            low = middle
        else:
            high = middle
    return high


def logistic(x, y, c=0.3, steps=100):
    """Newton fit of scikit-learn's LogisticRegression(C=c) objective: free intercept, L2 on the rest."""
    x = np.column_stack([x, np.ones(len(x))])
    ridge, w = np.diag([1.0] * (x.shape[1] - 1) + [0.0]), np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w)))
        step = np.linalg.solve(ridge + c * (x.T * (p * (1 - p))) @ x, ridge @ w + c * x.T @ (p - y))
        w = w - step
        if np.abs(step).max() < 1e-10:
            return w[:-1], w[-1]
    raise RuntimeError("Logistic fit did not converge")


def train(long, columns=COLUMNS):
    """Chooser as plain numbers; ``long`` has one row per question and budget, in FIXED order."""
    x = long[columns].to_numpy(float)
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale == 0, 1.0, scale)
    coef, intercept = logistic((x - mean) / scale, long.correct.to_numpy(float))
    model = {"columns": list(columns), "mean": mean.tolist(), "scale": scale.tolist(),
             "coef": coef.tolist(), "intercept": float(intercept)}
    value = predict(model, long)
    shape = (-1, len(FIXED))
    cost = long.cost.to_numpy().reshape(shape)
    model["prices"] = {str(t): price_for(value.reshape(shape), cost, t) for t in TARGETS}
    return model


def fit(run, model_dir, record):
    answers = pd.concat([pd.read_csv(p) for p in sorted(run.glob("shard*/responses.csv"))])
    right = answers[answers.method == "fixed"].set_index(["uid", "target_ratio"]).correct.astype(int)
    text = pd.read_csv(run / "compressed.csv", keep_default_na=False).drop_duplicates("uid").set_index("uid").original_prompt
    scorer, counter = Scorer(model_dir), TokenCounter()
    long = pd.DataFrame([{"uid": uid, **row} for uid in sorted(text.index) for row in budget_rows(text[uid], scorer, counter)])
    long["correct"] = [right[key] for key in zip(long.uid, long.ratio)]
    model = train(long)
    model.update(budgets=FIXED, questions=len(text), v3_weights=file_hash(Path(model_dir) / "model.safetensors"),
                 answers=digest(sorted(zip(long.uid, long.ratio.tolist(), long.correct.tolist()))),
                 note="Frozen before any final-test answer. Mean kept on new questions may drift from the target.")
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record, model)
    print(json.dumps(model["prices"]))


def apply(problems, model_dir, record, out):
    model = json.loads(record.read_text(encoding="utf-8"))
    if model["v3_weights"] != file_hash(Path(model_dir) / "model.safetensors"):
        raise ValueError("The budget model was fitted for other v3 weights")
    scorer, counter, rows = Scorer(model_dir), TokenCounter(), []
    for q in pd.read_csv(problems, keep_default_na=False, dtype={"ground_truth_answer": str}).to_dict("records"):
        options = budget_rows(q["original_prompt"], scorer, counter)
        value, cost = predict(model, options), np.array([o["cost"] for o in options])
        outputs = [("original", 1.0, 1.0, q["original_prompt"], None)]
        outputs += [("fixed", o["ratio"], o["cost"], o["output"], o["ratio"]) for o in options]
        for target, price in model["prices"].items():
            o = options[int(np.argmax(value - price * cost))]
            outputs.append(("v4", float(target), o["cost"], o["output"], o["ratio"]))
        for method, target, actual, output, chosen in outputs:
            rows.append({**{k: q[k] for k in ("uid", "base_group_id", "source_dataset", "original_prompt", "ground_truth_answer")},
                         "method": method, "target_ratio": target, "chosen_budget": chosen,
                         "actual_ratio": actual, "compressed_prompt": output})
    table = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_csv(table, out)
    print(table.groupby(["method", "target_ratio"]).actual_ratio.agg(["size", "mean"]).round(3).to_string())
    v4 = table[table.method == "v4"]
    print(v4.groupby(["target_ratio", "chosen_budget"]).size().unstack().to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fit", "apply"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--run", type=Path, default=Path("outputs/v4_curve_dev"))
    ap.add_argument("--record", type=Path, default=Path("results/paper/v4_budget_model.json"))
    ap.add_argument("--problems")
    ap.add_argument("--output", type=Path, default=Path("outputs/paper_test/v3_v4.csv"))
    args = ap.parse_args()
    if args.stage == "fit":
        fit(args.run, args.model_dir, args.record)
    else:
        apply(args.problems, args.model_dir, args.record, args.output)


if __name__ == "__main__":
    main()
