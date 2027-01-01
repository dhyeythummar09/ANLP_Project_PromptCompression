"""The simplest per-question budget: one keep-probability cutoff for all questions.

LLMLingua-2 (Appendix L, "Sample-Wise Dynamic Compression Ratio") lets the budget vary by keeping every
token above one shared cutoff. Added on 31 December 2026, after the final test, as a baseline for V4.
The cutoff gives each question a natural share of kept tokens; we take the nearest of the four budgets,
because only those have saved answers. As for V4, the cutoff is set on the 150 development questions so
that their mean cost meets the target. No reader calls.

    python -m src.v4.threshold_rule --model-dir <v3> --lingua-model <LLMLingua-2 snapshot>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, words
from src.utils.artifacts import atomic_json
from src.v4.after_test import (DATA, DEV, FIXED, LINGUA, TARGETS, TEST, answers, attach, families, interval,
                               read_csv)
from src.v4.risk import Scorer
from src.v4.type_only import within_type


def lingua_scorer(path):
    """LLMLingua-2's own keep probability per word (mean over its tokens) and the word's token count."""
    import torch
    from llmlingua import PromptCompressor
    model = PromptCompressor(model_name=str(path), use_llmlingua2=True, device_map="cpu")
    tokenizer = model.tokenizer

    def score(text):
        ids = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"]
        if ids.shape[1] > 512:
            raise ValueError("Question longer than the encoder window")
        with torch.inference_mode():
            keep = model.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.softmax(-1)[0, :, 1].numpy()
        _, parts, _ = model._PromptCompressor__merge_token_to_word(
            tokenizer.convert_ids_to_tokens(ids[0].tolist()), list(keep), force_tokens=[], token_map={}, force_reserve_digit=False)
        return np.array([np.mean(p) for p in parts]), np.array([len(p) for p in parts], float)
    return score


def v3_scorer(model_dir):
    model, counter = Scorer(model_dir), TokenCounter()
    return lambda text: (model(text)[0], np.array([counter(" " + w) for _, _, w in words(text)], float))


def picks_at(scores, cutoff):
    share = np.array([size[keep > cutoff].sum() / size.sum() for keep, size in scores])
    return np.abs(share[:, None] - np.array(FIXED)).argmin(1)


def cutoff_for(scores, cost, target):
    """Lowest cutoff at which the development questions' mean cost is within the target."""
    row, low, high = np.arange(len(scores)), 0.0, 1.0  # a higher cutoff never keeps more
    for _ in range(40):
        middle = (low + high) / 2
        if cost[row, picks_at(scores, middle)].mean() > target:
            low = middle
        else:
            high = middle
    return high


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--lingua-model", required=True)
    ap.add_argument("--only", choices=["v3", "llmlingua2"], help="one compressor, so that both can run at once; merges into the record")
    args = ap.parse_args()
    data = {s: read_csv(DATA / f"{s}.csv").set_index("uid") for s in ("dev", "test")}
    new, new_answers = read_csv(LINGUA / "compressed.csv"), answers(LINGUA, "llmlingua2")
    in_dev = new.uid.isin(set(data["dev"].index))
    locked = read_csv(TEST / "v3_v4.csv")
    dev_v3 = read_csv(DEV / "compressed.csv")

    def grid(table):
        return pd.DataFrame({"uid": table.uid, "ratio": table.target_ratio.astype(float), "cost": table.actual_ratio.astype(float)})
    sets = {"v3": (lambda: v3_scorer(args.model_dir), attach(grid(dev_v3[dev_v3.method == "fixed"]), answers(DEV, "fixed")),
                   attach(grid(locked[locked.method == "fixed"]), answers(TEST, "fixed"))),
            "llmlingua2": (lambda: lingua_scorer(args.lingua_model), attach(grid(new[in_dev]), new_answers),
                           attach(grid(pd.concat([new[~in_dev], read_csv(TEST / "llmlingua2.csv")])),
                                  pd.concat([new_answers, answers(TEST, "llmlingua2")])))}
    chosen = pd.read_csv(LINGUA / "picks.csv").set_index(["method", "target_ratio", "uid"]).chosen_ratio.sort_index()
    result = {}
    for name, (load, dev, test) in sets.items():
        if args.only not in (None, name):
            continue
        score, side = load(), {}
        for split, table in (("dev", dev), ("test", test)):
            uids = table.uid.to_numpy()[::len(FIXED)]
            side[split] = ([score(t) for t in data[split].original_prompt.loc[uids]], table.cost.to_numpy().reshape(-1, len(FIXED)),
                           table.correct.to_numpy(float).reshape(-1, len(FIXED)), uids)
        scores, cost, right, uids = side["test"]
        groups, row, task = families(test), np.arange(len(uids)), data["test"].source_dataset
        for target in TARGETS:
            def gain(pick):
                mean = cost[row, pick].mean()
                weights = np.array([np.interp(mean, cost.mean(0), unit) for unit in np.eye(len(FIXED))])
                return right[row, pick] - right @ weights
            cutoff = cutoff_for(side["dev"][0], side["dev"][1], target)
            rule = picks_at(scores, cutoff)
            ours = np.array([FIXED.index(r) for r in chosen.loc[name, target].loc[uids]])
            result[f"{name}@{target}"] = {
                "cutoff": cutoff, "kept": float(cost[row, rule].mean()), "accuracy": float(right[row, rule].mean()),
                "picks": {str(r): int((rule == i).sum()) for i, r in enumerate(FIXED)},
                "gain": interval(gain(rule), groups), "chooser_minus_threshold": interval(gain(ours) - gain(rule), groups),
                "chooser_gain": interval(gain(ours), groups), "within_type": interval(within_type(test, rule, task), groups)}
    record = Path("results/paper/after_test_threshold.json")
    if args.only and record.exists():
        result = {**json.loads(record.read_text(encoding="utf-8")), **result}
    atomic_json(record, dict(sorted(result.items())))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
