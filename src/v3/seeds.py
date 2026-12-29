"""Retrain matched teacher-only / teacher+criticality students over several seeds.

Same data, split and settings as the released v3 run; only the seed changes.
The original split is rebuilt and checked against the released test questions.

    python -m src.v3.seeds --seeds 42 43 44 --test-uids data/v3_results_for_teammates/test/responses.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.scorer.data import build_span_table
from src.utils.artifacts import atomic_json, file_hash
from src.v3.artifacts import read_json, write_jsonl
from src.v3.data import cached_teacher_labels, load_problems, split_questions
from src.v3.train import train


def write_questions(config, folder, expected_test):
    questions = load_problems(config["problems"])
    exposed = set().union(*(read_json(p)["exposed_uids"] for p in config["exposure_files"]))
    split = split_questions(questions, exposed, config["split"])
    if set(split["downstream"]["test"]) != expected_test:
        raise ValueError("The rebuilt split does not match the released v3 test questions")
    spans = {}
    for r in build_span_table(pd.read_csv(config["span_labels"], keep_default_na=False, low_memory=False)).to_dict("records"):
        spans.setdefault(r["uid"], []).append({"start": int(r["span_start"]), "end": int(r["span_end"]),
                                               "target": float(r["target"]), "category": r["span_category"]})
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "questions.jsonl", [{**q, "role": split["roles"][q["uid"]], "spans": spans.get(q["uid"], [])}
                                            for q in questions])
    roles = pd.Series(split["roles"]).value_counts().to_dict()
    print("split", roles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="src/v3/configs/student.json")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--test-uids", required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/v3_seeds"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    expected = set(pd.read_csv(args.test_uids, usecols=["uid"]).uid)
    for seed in args.seeds:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config["output_dir"] = str(args.output_dir / f"seed{seed}")
        # The save interval only affects resuming, not the optimisation.
        config["training"].update(seed=seed, require_cuda=False, cpu_threads=args.threads, save_every_steps=1000)
        folder = Path(config["output_dir"])
        if not (folder / "data/questions.jsonl").exists():
            write_questions(config, folder / "data", expected)
        cached_teacher_labels(config)
        atomic_json(folder / "resolved_config.json", {**config, "inputs_sha256": {
            k: file_hash(config[k]) for k in ("problems", "span_labels", "teacher_cache")}})
        train(config)
        for arm in ("teacher_only", "teacher_cf"):
            m = read_json(folder / "models" / arm / "metadata.json")
            print("RESULT", seed, arm, "best epoch", m["best_epoch"], "val", round(m["validation_bce"], 4),
                  "train/val", m["training_questions"], m["validation_questions"], "sec", round(m["seconds_this_invocation"]), flush=True)


if __name__ == "__main__":
    main()
