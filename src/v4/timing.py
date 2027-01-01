"""Compression time of V3 (fixed .50) and V4 (chooses its budget) on one CPU. No reader calls.

Added on 31 December 2026. Each question goes from raw text to compressed text; model loading is excluded.

    python -m src.v4.timing --model-dir <v3>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.compressor.budget import TokenCounter, select_to_budget
from src.utils.artifacts import atomic_json
from src.v4.budget import budget_rows, predict
from src.v4.risk import Scorer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = json.loads(Path("results/paper/v4_budget_model.json").read_text(encoding="utf-8"))
    scorer, counter, price = Scorer(args.model_dir), TokenCounter(), model["prices"]["0.5"]
    pool = pd.read_csv("data/processed/paper_20261229/test.csv", keep_default_na=False)
    texts = pool.sample(args.questions, random_state=0).original_prompt.tolist()

    def v3(text):
        return select_to_budget(text, scorer(text)[0], 0.5, counter).text

    def v4(text):
        rows = budget_rows(text, scorer, counter)
        cost = np.array([row["cost"] for row in rows])
        return rows[int(np.argmax(predict(model, rows) - price * cost))]["output"]

    methods, spent = {"v3": v3, "v4": v4}, {"v3": [], "v4": []}
    for text in texts[:10]:  # warm-up
        for run in methods.values():
            run(text)
    for _ in range(args.repeats):
        for text in texts:
            for name, run in methods.items():
                start = time.perf_counter()
                run(text)
                spent[name].append(1000 * (time.perf_counter() - start))
    result = {"device": "laptop CPU", "threads": args.threads, "questions": args.questions, "repeats": args.repeats}
    result.update({name: {"median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90))} for name, ms in spent.items()})
    atomic_json(Path("results/paper/v4_timing.json"), result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
