"""LLMLingua-2 on the final questions, with the same budget controller as before.

    python -m src.v4.llmlingua_test --model <pinned local snapshot> --problems <test.csv>
"""
import argparse
import math
from pathlib import Path

import pandas as pd

from src.compressor.budget import TokenCounter
from src.compressor.compress import BaselineRunner
from src.utils.artifacts import atomic_csv

RATIOS = (0.5, 0.6, 0.75)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--output", type=Path, default=Path("outputs/paper_test/llmlingua2.csv"))
    ap.add_argument("--ratios", nargs="+", type=float, default=RATIOS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    questions = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).head(args.limit)
    runner, counter = BaselineRunner("cpu", None, args.model), TokenCounter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.output, keep_default_na=False, dtype={"ground_truth_answer": str}).to_dict("records") if args.output.exists() else []
    done = {r["uid"] for r in rows}
    for i, q in enumerate(questions.to_dict("records"), 1):
        if q["uid"] in done:
            continue
        text, total = q["original_prompt"], counter(q["original_prompt"])
        for ratio in args.ratios:
            output, status, _ = runner.run_budgeted("llmlingua2_budgeted", text, ratio, math.floor(ratio * total), counter)
            rows.append({**{k: q[k] for k in ("uid", "base_group_id", "source_dataset", "original_prompt", "ground_truth_answer")},
                         "method": "llmlingua2", "target_ratio": ratio, "actual_ratio": counter(output) / total,
                         "compressed_prompt": output, "status": status})
        if i % 20 == 0 or i == len(questions):
            atomic_csv(pd.DataFrame(rows), args.output)
            print(i, "of", len(questions), flush=True)


if __name__ == "__main__":
    main()
