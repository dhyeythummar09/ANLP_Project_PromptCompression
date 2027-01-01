"""Pick the better whole shortened prompt; check 3 in docs/paper_after_test_plan.md.

    python -m src.v4.pick_version clues --split dev --model-dir <v3>
    python -m src.v4.pick_version clues --split test --model-dir <v3>
    python -m src.v4.pick_version report
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import words
from src.utils.artifacts import atomic_csv, atomic_json
from src.v4.after_test import DATA, DEV, LINGUA, TEST, answers, deleted_words, interval, read_csv
from src.v4.budget import COLUMNS, TARGETS, logistic, predict, price_for
from src.v4.collect import FIXED
from src.v4.risk import Scorer, features

OUT = Path("outputs/paper_pick_version")
RELATION = {"more", "less", "than", "left", "right", "before", "after", "first", "last", "each", "every", "all", "some",
            "any", "only", "if", "then", "older", "newer", "above", "below", "between", "total", "half", "twice"}
STRUCTURE = ["options_lost", "ask_lost", "names_lost", "relations_lost", "longest_gap"]
CLUES = {"clues": [*COLUMNS, "is_llmlingua2"], "clues_and_structure": [*COLUMNS, "is_llmlingua2", *STRUCTURE]}
METHODS = ("fixed", "llmlingua2")
VERSIONS = [(m, r) for m in METHODS for r in FIXED]


def structure(text, deleted):
    """What the reader loses in form: shares deleted, and the longest deleted run."""
    units, gone = words(text), {s for s, _ in deleted}
    lost = [s in gone for s, _, _ in units]
    share = lambda rows: float(np.mean([lost[i] for i in rows])) if rows else 0.0
    bare = [re.sub(r"^\W+|\W+$", "", w) for _, _, w in units]
    end = text.rfind("?")
    start = max((m.end() for m in re.finditer(r"[.!?\n]\s*", text[:max(end, 0)])), default=0)
    names = {b for i, b in enumerate(bare) if i and re.fullmatch(r"[A-Z][a-z]+", b) and not re.search(r"[.!?:]$", units[i - 1][2])}
    left = {b for b, g in zip(bare, lost) if not g}
    run = longest = 0
    for g in lost:
        run = run + 1 if g else 0
        longest = max(longest, run)
    return {"options_lost": share([i for i, u in enumerate(units) if re.fullmatch(r"\([A-Z]\)", u[2])]),
            "ask_lost": share([i for i, (s, e, _) in enumerate(units) if end >= 0 and s >= start and s <= end]),
            "names_lost": float(np.mean([n not in left for n in names])) if names else 0.0,
            "relations_lost": share([i for i, b in enumerate(bare) if b.lower() in RELATION]),
            "longest_gap": float(np.log1p(longest))}


def clues(split, model_dir):
    if split == "dev":
        parts, right = [DEV / "compressed.csv", LINGUA / "compressed.csv"], {"fixed": answers(DEV, "fixed"), "llmlingua2": answers(LINGUA, "llmlingua2")}
    else:
        parts = [TEST / "v3_v4.csv", LINGUA / "compressed.csv", TEST / "llmlingua2.csv"]
        right = {"fixed": answers(TEST, "fixed"), "llmlingua2": pd.concat([answers(LINGUA, "llmlingua2"), answers(TEST, "llmlingua2")])}
    questions = read_csv(DATA / f"{split}.csv").set_index("uid")
    table = pd.concat([read_csv(p) for p in parts], ignore_index=True)
    table = table[table.method.isin(METHODS) & table.uid.isin(questions.index)]
    table = table.assign(order=table.method.map(METHODS.index)).sort_values(["uid", "order", "target_ratio"], ignore_index=True)
    if list(zip(table.method, table.target_ratio)) != VERSIONS * len(questions):
        raise ValueError("Every question needs all eight versions exactly once")
    scorer, rows = Scorer(model_dir), []
    for uid, group in table.groupby("uid", sort=False):
        text = questions.original_prompt[uid]
        keep, risk = scorer(text)
        for r in group.itertuples():
            gone = deleted_words(text, r.compressed_prompt)
            rows.append({"uid": uid, "family": questions.base_group_id[uid], "task": questions.source_dataset[uid],
                         "method": r.method, "ratio": r.target_ratio, "cost": r.actual_ratio,
                         "correct": int(right[r.method][uid, r.target_ratio]), "is_llmlingua2": float(r.method == "llmlingua2"),
                         **features(text, gone, keep, risk), **structure(text, gone)})
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(rows), OUT / f"{split}.csv")
    print(split, len(rows))


def fit(long, columns):
    x = long[columns].to_numpy(float)
    mean, scale = x.mean(0), np.where(x.std(0) == 0, 1.0, x.std(0))
    coef, intercept = logistic((x - mean) / scale, long.correct.to_numpy(float))
    return {"columns": list(columns), "mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "intercept": float(intercept)}


def grid(values, count):
    return np.asarray(values, float).reshape(-1, count)


def held_out(long, columns, folds=5, repeats=5):
    """Predictions for question families never seen in fitting."""
    names, total = np.array(sorted(long.family.unique())), np.zeros(len(long))
    for seed in range(repeats):
        fold = dict(zip(np.random.default_rng(seed).permutation(names), np.arange(len(names)) % folds))
        part = long.family.map(fold).to_numpy()
        for k in range(folds):
            total[part == k] += predict(fit(long[part != k], columns), long[part == k])
    return total / repeats


def log_loss(long, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(long.correct * np.log(p) + (1 - long.correct) * np.log(1 - p)).mean())


def outcome(long, value, price, count=len(VERSIONS)):
    """Per question: picked version minus fixed LLMLingua-2 at the same mean tokens."""
    cost, right = grid(long.cost, count), grid(long.correct, count)
    pick, rows = np.argmax(grid(value, count) - price * cost, axis=1), np.arange(len(cost))
    mean, last = float(cost[rows, pick].mean()), slice(count - len(FIXED), count)
    curve = cost[:, last].mean(0)
    weights = np.array([np.interp(mean, curve, unit) for unit in np.eye(len(FIXED))])
    mine = right[rows, pick]
    return mine - right[:, last] @ weights, {"kept": mean, "accuracy": float(mine.mean()),
        "llmlingua2_at_same_cost": float((right[:, last] @ weights).mean()), "picked_llmlingua2": float((pick >= count - len(FIXED)).mean())}


def with_type(long, names):
    """Knows only the question type, the compressor and the budget."""
    log_ratio, new = np.log(long.ratio), {}
    for m in METHODS:
        mine = (long.method == m).astype(float)
        new[f"{m}|ratio"] = mine * log_ratio
        for n in names:
            new[f"{m}|{n}"] = mine * (long.task == n)
            new[f"{m}|{n}|ratio"] = mine * (long.task == n) * log_ratio
    return long.assign(**new), list(new)


def report(record):
    dev, test = pd.read_csv(OUT / "dev.csv"), pd.read_csv(OUT / "test.csv")
    names = sorted(dev.task.unique())
    (dev, typed), (test, _) = with_type(dev, names), with_type(test, names)
    lingua_dev, lingua_test = dev[dev.method == "llmlingua2"], test[test.method == "llmlingua2"]
    groups = test.family.to_numpy()[::len(VERSIONS)]
    inside = {name: held_out(dev, columns) for name, columns in {**CLUES, "type_only": typed}.items()}
    result = {"questions": len(groups), "dev_log_loss": {k: log_loss(dev, v) for k, v in inside.items()}}
    result["chosen_clues"] = chosen = min(CLUES, key=lambda k: result["dev_log_loss"][k])
    for target in TARGETS:
        delta, block = {}, {}
        for name, columns in {**CLUES, "type_only": typed}.items():
            model = fit(dev, columns)
            price = price_for(grid(predict(model, dev), len(VERSIONS)), grid(dev.cost, len(VERSIONS)), target)
            delta[name], block[name] = outcome(test, predict(model, test), price)
            own = price_for(grid(inside[name], len(VERSIONS)), grid(dev.cost, len(VERSIONS)), target)
            block[name]["dev_held_out_gain"] = float(outcome(dev, inside[name], own)[0].mean())
        budget = fit(lingua_dev, COLUMNS)
        price = price_for(grid(predict(budget, lingua_dev), len(FIXED)), grid(lingua_dev.cost, len(FIXED)), target)
        delta["llmlingua2_budget_only"], block["llmlingua2_budget_only"] = outcome(lingua_test, predict(budget, lingua_test), price, len(FIXED))
        for name in delta:
            block[name]["minus_llmlingua2_at_same_cost"] = interval(delta[name], groups)
            if name != chosen:
                block[name]["chosen_minus_this"] = interval(delta[chosen] - delta[name], groups)
        result[str(target)] = block
    main, typed_gain = (result["0.5"][k]["minus_llmlingua2_at_same_cost"] for k in (chosen, "type_only"))
    result["go"] = bool(main["ci95"][0] > 0 and main["difference"] > typed_gain["difference"])
    atomic_json(record, result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["clues", "report"])
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--model-dir")
    ap.add_argument("--record", type=Path, default=Path("results/paper/after_test_pick_version.json"))
    args = ap.parse_args()
    if args.stage == "clues":
        clues(args.split, args.model_dir)
    else:
        report(args.record)


if __name__ == "__main__":
    main()
