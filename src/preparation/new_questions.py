"""Pick unused questions for the paper: a development set and a sealed final test.

Both are drawn together, before any new result is seen, from the same public
sources as the original 1,000. No question family appears in the original data
or in both sets. GSM-IC contributes one distracted variant per base question.

    python -m src.preparation.new_questions --sources <folder> \
        --existing data/processed/team_v2_20261021/problems.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.preparation.schema import prepare_problems
from src.utils.artifacts import atomic_csv, atomic_json, claim_output, digest, file_hash

BBH = ("date_understanding", "formal_fallacies", "logical_deduction_three_objects", "navigate",
       "object_counting", "tracking_shuffled_objects_three_objects")
QUOTAS = {"test": {**{f"bbh_{t}": 62 for t in BBH}, "gsm8k": 188, "gsm_ic": 40},
          "dev": {**{f"bbh_{t}": 15 for t in BBH}, "gsm8k": 50, "gsm_ic": 10}}
SEED = 20261229


def load_sources(folder):
    rows = []
    for task in BBH:
        for i, x in enumerate(json.loads((folder / f"bbh_{task}.json").read_text(encoding="utf-8"))["examples"]):
            rows.append((f"bbhsrc_{task}_{i}", f"bbh_{task}", x["input"], x["target"], ""))
    lines = (folder / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines()
    for i, x in enumerate(map(json.loads, lines)):
        rows.append((f"gsm8ksrc_{i}", "gsm8k", x["question"], x["answer"].split("####")[-1].strip(), ""))
    for name in ("2step", "mstep"):
        for i, x in enumerate(json.loads((folder / f"GSM-IC_{name}.json").read_text(encoding="utf-8"))):
            rows.append((f"gsmicsrc_{name}_{i}", "gsm_ic", x["new_question"], str(x["answer"]), x["original_question"]))
    return pd.DataFrame(rows, columns=["example_id", "source_dataset", "original_prompt", "ground_truth_answer", "clean_question"])


def choose(pool, used, quotas=QUOTAS, seed=SEED):
    """Seeded hash order; the first unused family fills test, then dev."""
    pool = pool[~pool.base_group_id.isin(used)].copy()
    pool["order"] = [digest([seed, uid]) for uid in pool.uid]
    pool = pool.sort_values("order").drop_duplicates("base_group_id")
    chosen = {}
    for role, quota in quotas.items():
        parts = []
        for source, count in quota.items():
            part = pool[pool.source_dataset == source].head(count)
            if len(part) < count:
                raise ValueError(f"Only {len(part)} unused {source} families for {role}; {count} needed")
            parts.append(part)
        chosen[role] = pd.concat(parts).drop(columns="order")
        pool = pool[~pool.uid.isin(chosen[role].uid)]
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True, type=Path)
    ap.add_argument("--existing", required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("data/processed/paper_20261229"))
    ap.add_argument("--record", type=Path, default=Path("results/paper/question_split.json"))
    args = ap.parse_args()
    existing = pd.read_csv(args.existing, keep_default_na=False)
    pool = prepare_problems(load_sources(args.sources))
    chosen = choose(pool, set(existing.base_group_id))
    claim_output(args.output_dir)
    args.output_dir.mkdir(parents=True)
    record = {"seed": SEED, "quotas": QUOTAS, "existing": file_hash(args.existing),
              "sources": {p.name: file_hash(p) for p in sorted(args.sources.iterdir())}}
    for role, table in chosen.items():
        atomic_csv(table, args.output_dir / f"{role}.csv")
        record[role] = {"questions": len(table), "sha256": file_hash(args.output_dir / f"{role}.csv"),
                        "uids": sorted(table.uid)}
        print(role, len(table), table.source_dataset.value_counts().to_dict())
    args.record.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.record, record)


if __name__ == "__main__":
    main()
