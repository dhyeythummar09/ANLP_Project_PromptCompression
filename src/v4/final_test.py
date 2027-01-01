"""Final test: assemble every compressed prompt, then report the planned comparisons.

See docs/paper_final_test_plan.md, fixed before any final-test answer.

    python -m src.v4.final_test seeds --problems data/processed/paper_20261229/test.csv
    python -m src.v4.final_test build
    python -m src.v4.collect read --output-dir outputs/paper_test --shard 0/3 --limit-inr <cap>
    python -m src.v4.final_test report
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import TokenCounter, select_to_budget
from src.utils.artifacts import atomic_csv, atomic_json, file_hash
from src.utils.statistics import cluster_ci

SEEDS = (42, 43, 44)
ARMS = ("teacher_only", "teacher_cf")
KEYS = ["uid", "base_group_id", "source_dataset", "original_prompt", "ground_truth_answer"]
CURVES = {"fixed": (0.4, 0.5, 0.6, 0.75), "llmlingua2": (0.5, 0.6, 0.75)}


def compress_seeds(problems, runs, out, ratio=0.5):
    import torch
    from transformers import AutoTokenizer
    from src.v3.artifacts import read_json
    from src.v3.model import encode_question, predict_words
    from src.v3.train import load_model
    questions = pd.read_csv(problems, keep_default_na=False, dtype={"ground_truth_answer": str}).to_dict("records")
    counter, rows = TokenCounter(), []
    torch.set_num_threads(6)
    for seed in SEEDS:
        run = runs / f"seed{seed}"
        config = read_json(run / "resolved_config.json")
        tokenizer = AutoTokenizer.from_pretrained(run / "initialization/tokenizer", local_files_only=True)
        for arm in ARMS:
            weights = run / "models" / arm / "best.pt"
            if file_hash(weights) != read_json(weights.with_name("metadata.json"))["best_weights_sha256"]:
                raise ValueError(f"Unexpected weights: {weights}")
            model = load_model(config, weights, torch.device("cpu"))
            for q in questions:
                text = q["original_prompt"]
                item = encode_question({**q, "spans": []}, tokenizer)
                chosen = select_to_budget(text, predict_words(model, item, "cpu"), ratio, counter)
                rows.append({**{k: q[k] for k in KEYS}, "method": f"{arm}_s{seed}", "target_ratio": ratio,
                             "actual_ratio": chosen.tokens / counter(text), "compressed_prompt": chosen.text})
            print(seed, arm, "done", flush=True)
    atomic_csv(pd.DataFrame(rows), out)


def build(folder):
    parts = [pd.read_csv(folder / name, keep_default_na=False, dtype={"ground_truth_answer": str})
             for name in ("v3_v4.csv", "llmlingua2.csv", "seeds.csv")]
    if "status" in parts[1] and (parts[1].status != "ok").any():
        print("LLMLingua-2 non-ok:", parts[1].status.value_counts().to_dict())
    table = pd.concat(parts, ignore_index=True)[[*KEYS, "method", "target_ratio", "actual_ratio", "compressed_prompt"]]
    size = table.groupby(["method", "target_ratio"]).size()
    if table.duplicated(["uid", "method", "target_ratio"]).any() or size.nunique() != 1:
        raise ValueError(f"Incomplete grid: {size.to_dict()}")
    if (table.compressed_prompt.str.strip() == "").any():
        raise ValueError("Empty compressed prompts")
    atomic_csv(table, folder / "compressed.csv")
    unique = table.drop_duplicates(["uid", "compressed_prompt"])
    print(table.groupby(["method", "target_ratio"]).actual_ratio.agg(["size", "mean", "max"]).round(3).to_string())
    print("conditions", len(table), "unique calls", len(unique))
    first = table[~table.method.str.contains("_s4")]
    print("without seed models", len(first.drop_duplicates(["uid", "compressed_prompt"])))


def at_cost(right, kept, method, mean):
    """Per-question accuracy of a fixed-ratio method, read off its curve at ``mean`` tokens."""
    ratios = list(CURVES[method])
    cost = kept[method][ratios].mean().to_numpy()
    weights = np.array([np.interp(mean, cost, unit) for unit in np.eye(len(ratios))])
    return right[method][ratios].to_numpy() @ weights


def compare(delta, groups):
    return {"difference": float(np.mean(delta)), "ci95": list(cluster_ci(delta, groups, bootstrap=5000))}


def report(folder, record):
    answers = pd.concat([pd.read_csv(p) for p in sorted(folder.glob("shard*/responses.csv"))], ignore_index=True)
    expected = len(pd.read_csv(folder / "compressed.csv", usecols=["uid"]))
    if len(answers) != expected or answers.duplicated(["uid", "method", "target_ratio"]).any():
        raise ValueError(f"Incomplete run: {len(answers)} of {expected}")
    answers["correct"] = answers.correct.astype(int)
    right = answers.pivot(index="uid", columns=["method", "target_ratio"], values="correct")
    kept = answers.pivot(index="uid", columns=["method", "target_ratio"], values="actual_ratio")
    info = answers.drop_duplicates("uid").set_index("uid").loc[right.index]
    groups = info.base_group_id.to_numpy()
    result = {"questions": len(right),
              "accuracy": {f"{m}@{r}": {"accuracy": float(right[m, r].mean()), "kept": float(kept[m, r].mean()),
                                        "by_task": right[m, r].groupby(info.source_dataset).mean().round(4).to_dict()}
                           for m, r in right.columns},
              "unreadable": {f"{m}@{r}": int(n) for (m, r), n in
                             answers[~answers.parsed.astype(bool)].groupby(["method", "target_ratio"]).size().items()}}
    result["v4"] = {}
    for target in (0.5, 0.6):
        mine, mean = right["v4", target].to_numpy(), float(kept["v4", target].mean())
        result["v4"][str(target)] = {"role": "PRIMARY" if target == 0.5 else "secondary", "kept": mean,
            **{f"minus_{m}_at_same_cost": compare(mine - at_cost(right, kept, m, mean), groups) for m in CURVES}}
    gaps = {s: (right[f"teacher_cf_s{s}", 0.5] - right[f"teacher_only_s{s}", 0.5]).to_numpy() for s in SEEDS}
    result["criticality_minus_teacher_only"] = {"mean_of_seeds": compare(np.mean(list(gaps.values()), axis=0), groups),
                                                "by_seed": {str(s): compare(g, groups) for s, g in gaps.items()}}
    result["fixed_v3_minus_llmlingua2"] = {str(r): compare((right["fixed", r] - right["llmlingua2", r]).to_numpy(), groups)
                                           for r in CURVES["llmlingua2"]}
    record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record, result)
    print(json.dumps({k: v for k, v in result.items() if k != "accuracy"}, indent=1))
    for name, a in result["accuracy"].items():
        print(f"{name:22s} {a['accuracy']:.3f} kept {a['kept']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["seeds", "build", "report"])
    ap.add_argument("--folder", type=Path, default=Path("outputs/paper_test"))
    ap.add_argument("--runs", type=Path, default=Path("outputs/v3_seeds"))
    ap.add_argument("--problems")
    ap.add_argument("--ratio", type=float, default=0.5, help="budget for the seeds stage")
    ap.add_argument("--record", type=Path, default=Path("results/paper/final_test.json"))
    args = ap.parse_args()
    if args.stage == "seeds":
        compress_seeds(args.problems, args.runs, args.folder / "seeds.csv", args.ratio)
    elif args.stage == "build":
        build(args.folder)
    else:
        report(args.folder, args.record)


if __name__ == "__main__":
    main()
