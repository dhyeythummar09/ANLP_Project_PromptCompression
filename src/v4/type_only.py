"""How much of the learned budget is just knowing the question type? Added after the final test (exploratory).

The same recipe as the budget chooser, but the only clues are the question type and the budget. Also
reported: the chooser's gain when it is compared with fixed budgets inside each question type.

    python -m src.v4.type_only --model-dir <v3>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter
from src.utils.artifacts import atomic_csv, atomic_json
from src.v4.after_test import (DATA, DEV, LINGUA, TARGETS, TEST, answers, attach, families, gain, interval,
                               lingua_options, read_csv, train, v3_options)
from src.v4.risk import Scorer


def type_clues(table, task):
    names = sorted(task.unique())
    kind = task.loc[table.uid].to_numpy()
    clues = {f"t_{n}": (kind == n).astype(float) for n in names}
    clues |= {f"t_{n}_r": (kind == n) * np.log(table.ratio.to_numpy()) for n in names}
    clues["log_ratio"] = np.log(table.ratio.to_numpy())
    return table.assign(**clues), list(clues)


def within_type(table, picks, task):
    """Gain over the fixed-budget curve of the question's own type, at that type's own average cost."""
    kind = task.loc[table.uid[::4]].to_numpy()
    right, cost = (table[c].to_numpy(float).reshape(-1, 4) for c in ("correct", "cost"))
    row, out = np.arange(len(right)), np.zeros(len(right))
    for name in np.unique(kind):
        m = kind == name
        mean = cost[row, picks][m].mean()
        weights = np.array([np.interp(mean, cost[m].mean(0), unit) for unit in np.eye(4)])
        out[m] = right[row, picks][m] - right[m] @ weights
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--record", type=Path, default=Path("results/paper/after_test_type_only.json"))
    args = ap.parse_args()
    scorer, counter = Scorer(args.model_dir), TokenCounter()
    task = {s: read_csv(DATA / f"{s}.csv").set_index("uid").source_dataset for s in ("dev", "test")}
    new = read_csv(LINGUA / "compressed.csv")
    in_dev, done = new.uid.isin(set(task["dev"].index)), answers(LINGUA, "llmlingua2")
    sets = {
        "v3": (attach(v3_options("dev", scorer, counter), answers(DEV, "fixed")),
               attach(v3_options("test", scorer, counter), answers(TEST, "fixed")),
               json.loads(Path("results/paper/v4_budget_model.json").read_text(encoding="utf-8"))),
        "llmlingua2": (attach(lingua_options(new[in_dev], scorer), done),
                       attach(lingua_options(pd.concat([new[~in_dev], read_csv(TEST / "llmlingua2.csv")]), scorer),
                              pd.concat([done, answers(TEST, "llmlingua2")])), None)}
    result, chosen = {}, []
    for name, (dev, test, model) in sets.items():
        model, groups = model or train(dev), families(test)
        dev, clues = type_clues(dev, task["dev"])
        test, _ = type_clues(test, task["test"])
        simple = train(dev, clues)
        for target in TARGETS:
            full, picks, summary = gain(model, test, target)
            plain, _, plain_summary = gain(simple, test, target)
            chosen.append(pd.DataFrame({"uid": test.uid.to_numpy()[::4], "method": name, "target_ratio": target,
                                        "chosen_ratio": test.ratio.to_numpy().reshape(-1, 4)[np.arange(len(picks)), picks]}))
            result[f"{name}@{target}"] = {
                "chooser": {"kept": summary["kept"], "accuracy": summary["accuracy"], "gain": interval(full, groups)},
                "type_only": {"kept": plain_summary["kept"], "accuracy": plain_summary["accuracy"], "gain": interval(plain, groups)},
                "chooser_minus_type_only": interval(full - plain, groups),
                "chooser_within_type": interval(within_type(test, picks, task["test"]), groups)}
    atomic_json(args.record, result)
    atomic_csv(pd.concat(chosen), LINGUA / "picks.csv")  # used by src.analysis.grading_check
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
