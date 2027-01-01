"""Two checks added after the final test; see docs/paper_after_test_plan.md.

    python -m src.v4.after_test span-head --model-dir <v3>
    python -m src.v4.after_test build
    python -m src.v4.collect read --output-dir outputs/paper_lingua_budget --shard 0/2 --limit-inr 170
    python -m src.v4.after_test lingua --model-dir <v3>
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, words
from src.utils.artifacts import atomic_csv, atomic_json
from src.utils.statistics import cluster_ci
from src.v4.budget import COLUMNS, TARGETS, budget_rows, predict, train
from src.v4.collect import FIXED
from src.v4.final_test import KEYS
from src.v4.risk import SPAN_HEAD, WORD_HEAD, Scorer, features

DATA = Path("data/processed/paper_20261229")
DEV, TEST, LINGUA = Path("outputs/v4_curve_dev"), Path("outputs/paper_test"), Path("outputs/paper_lingua_budget")
WITHOUT = {"span_head": ["risk_mean", *SPAN_HEAD], "word_head": ["keep_mean", *WORD_HEAD]}


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"ground_truth_answer": str})


def answers(folder, method):
    table = pd.concat([pd.read_csv(p) for p in sorted(folder.glob("shard*/responses.csv"))])
    table = table[table.method == method]
    if table.duplicated(["uid", "target_ratio"]).any():
        raise ValueError(f"Duplicate answers in {folder}")
    return table.set_index(["uid", "target_ratio"]).correct.astype(int)


def attach(long, right):
    """One row per question and budget, sorted, each with its answer."""
    long = long.sort_values(["uid", "ratio"], ignore_index=True)
    if long.ratio.tolist() != list(FIXED) * long.uid.nunique():
        raise ValueError("Every question needs every budget exactly once")
    return long.assign(correct=[right[key] for key in zip(long.uid, long.ratio)])


def gain(model, test, target):
    """Per question: chooser minus the fixed budget at the same mean tokens."""
    shape = (-1, len(FIXED))
    cost, right = test.cost.to_numpy().reshape(shape), test.correct.to_numpy().reshape(shape)
    pick = np.argmax(predict(model, test).reshape(shape) - model["prices"][str(target)] * cost, axis=1)
    rows = np.arange(len(pick))
    mean = float(cost[rows, pick].mean())
    weights = np.array([np.interp(mean, cost.mean(0), unit) for unit in np.eye(len(FIXED))])
    mine = right[rows, pick]
    summary = {"kept": mean, "accuracy": float(mine.mean()), "fixed_at_same_cost": float((right @ weights).mean()),
               "picks": {str(r): int((pick == i).sum()) for i, r in enumerate(FIXED)}}
    return mine - right @ weights, pick, summary


def interval(delta, groups):
    return {"difference": float(np.mean(delta)), "ci95": list(cluster_ci(delta, groups, bootstrap=5000))}


def families(test):
    table = read_csv(DATA / "test.csv").set_index("uid").base_group_id
    return table.loc[test.uid.to_numpy()[::len(FIXED)]].to_numpy()


def v3_options(split, scorer, counter):
    return pd.DataFrame([{"uid": q.uid, **{k: v for k, v in row.items() if k != "output"}}
                         for q in read_csv(DATA / f"{split}.csv").itertuples()
                         for row in budget_rows(q.original_prompt, scorer, counter)])


def span_head(model_dir, frozen_path, record):
    scorer, counter = Scorer(model_dir), TokenCounter()
    dev = attach(v3_options("dev", scorer, counter), answers(DEV, "fixed"))
    test = attach(v3_options("test", scorer, counter), answers(TEST, "fixed"))
    groups, result = families(test), {"questions": test.uid.nunique()}
    models = {"all_clues": train(dev)}
    models.update({f"without_{name}": train(dev, [c for c in COLUMNS if c not in drop]) for name, drop in WITHOUT.items()})
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    # scikit-learn stopped just short of the optimum, so predictions agree to ~0.0015, not exactly.
    if not np.allclose(predict(models["all_clues"], dev), predict(frozen, dev), atol=0.005):
        raise ValueError("Refitting with all clues does not reproduce the frozen v4 chooser")
    models["all_clues"] = frozen
    locked = read_csv(TEST / "v3_v4.csv")
    for target in TARGETS:
        delta, picks, block = {}, {}, {}
        for name, model in models.items():
            delta[name], picks[name], block[name] = gain(model, test, target)
            block[name]["minus_fixed_at_same_cost"] = interval(delta[name], groups)
        saved = locked[(locked.method == "v4") & (locked.target_ratio == target)].set_index("uid").chosen_budget
        if not np.array_equal(saved.loc[test.uid[::len(FIXED)]].astype(float), np.array(FIXED)[picks["all_clues"]]):
            raise ValueError("Budgets differ from the ones used in the final test")
        for name in WITHOUT:
            block[f"{name}_contribution"] = interval(delta["all_clues"] - delta[f"without_{name}"], groups)
            block[f"without_{name}"]["changed_picks"] = int((picks["all_clues"] != picks[f"without_{name}"]).sum())
        result[str(target)] = block
    atomic_json(record, result)
    print(json.dumps(result, indent=1))


def deleted_words(text, output):
    """Character ranges of source words with nothing left in ``output`` (earliest match)."""
    kept, cursor = [], 0
    source = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\w+|[^\w\s]", text)]
    for token in re.findall(r"\w+|[^\w\s]", output):
        while cursor < len(source) and source[cursor][2] != token:
            cursor += 1
        if cursor == len(source):
            raise ValueError(f"Output token not in source order: {token!r}")
        kept.append(source[cursor][:2])
        cursor += 1
    return [[s, e] for s, e, _ in words(text) if not any(a < e and b > s for a, b in kept)]


def build():
    """Only the prompts that still need an answer."""
    table = pd.concat([read_csv(LINGUA / "dev.csv"), read_csv(LINGUA / "test40.csv")], ignore_index=True)
    size = table.groupby("target_ratio").size().to_dict()
    if size != {0.4: 750, 0.5: 150, 0.6: 150, 0.75: 150} or table.duplicated(["uid", "target_ratio"]).any():
        raise ValueError(f"Incomplete grid: {size}")
    if (table.status != "ok").any() or (table.compressed_prompt.str.strip() == "").any():
        raise ValueError(f"Unusable outputs: {table.status.value_counts().to_dict()}")
    atomic_csv(table[[*KEYS, "method", "target_ratio", "actual_ratio", "compressed_prompt"]], LINGUA / "compressed.csv")
    print(table.groupby("target_ratio").actual_ratio.agg(["size", "mean", "max"]).round(3).to_string())


def lingua_options(table, scorer):
    rows = []
    for text, group in table.groupby("original_prompt", sort=False):
        keep, risk = scorer(text)
        rows += [{"uid": r.uid, "ratio": r.target_ratio, "cost": r.actual_ratio,
                  **features(text, deleted_words(text, r.compressed_prompt), keep, risk)} for r in group.itertuples()]
    return pd.DataFrame(rows)


def lingua(model_dir, record):
    scorer, new = Scorer(model_dir), read_csv(LINGUA / "compressed.csv")
    done = answers(LINGUA, "llmlingua2")
    if len(done) != len(new):
        raise ValueError(f"Incomplete run: {len(done)} of {len(new)} answers")
    dev_uids = set(read_csv(DATA / "dev.csv").uid)
    is_dev = new.uid.isin(dev_uids)
    dev = attach(lingua_options(new[is_dev], scorer), done)
    test = attach(lingua_options(pd.concat([new[~is_dev], read_csv(TEST / "llmlingua2.csv")]), scorer),
                  pd.concat([done, answers(TEST, "llmlingua2")]))
    model, groups = train(dev), families(test)
    curve = lambda t: {str(r): {"kept": float(g.cost.mean()), "accuracy": float(g.correct.mean())} for r, g in t.groupby("ratio")}
    result = {"questions": test.uid.nunique(), "fixed_dev": curve(dev), "fixed_test": curve(test), "chooser": model}
    task = read_csv(DATA / "test.csv").set_index("uid").source_dataset
    for target in TARGETS:
        delta, _, block = gain(model, test, target)
        block["minus_fixed_at_same_cost"] = interval(delta, groups)
        block["gain_by_task"] = pd.Series(delta).groupby(task.loc[test.uid[::len(FIXED)]].to_numpy()).mean().round(4).to_dict()
        result[str(target)] = block
    atomic_json(record, result)
    print(json.dumps({k: v for k, v in result.items() if k != "chooser"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["span-head", "build", "lingua"])
    ap.add_argument("--model-dir")
    ap.add_argument("--results", type=Path, default=Path("results/paper"))
    args = ap.parse_args()
    if args.stage == "span-head":
        span_head(args.model_dir, args.results / "v4_budget_model.json", args.results / "after_test_span_head.json")
    elif args.stage == "build":
        build()
    else:
        lingua(args.model_dir, args.results / "after_test_lingua_budget.json")


if __name__ == "__main__":
    main()
