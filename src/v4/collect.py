"""Where along v3's deletion order does each question break?

Asks the reader the original, v3 at several budgets, and v3 with stepwise
rescoring. Any stopping rule that follows v3's order can then be compared
offline, by looking up the answer at the budget it would have chosen.

    python -m src.v4.collect compress --model-dir <v3> --problems data/processed/paper_20261229/dev.csv
    python -m src.v4.collect read --shard 0/3 --limit-inr 100
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.compressor.budget import TokenCounter, select_to_budget
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, digest, file_hash, resume_manifest
from src.v3.reader import open_reader
from src.v4.compress import STEP, deletion_path, fill

FIXED = (0.4, 0.5, 0.6, 0.75)
STEPS = (0.5, 0.75)
TRANSIENT = {"rate_limit", "network_error", "server_error"}


def compress(questions, scorer, counter):
    rows = []
    for q in questions:
        text, total = q["original_prompt"], counter(q["original_prompt"])
        keep, _ = scorer(text)
        path = deletion_path(text, scorer, counter, STEP)
        outputs = [("original", 1.0, text)]
        outputs += [("fixed", r, select_to_budget(text, keep, r, counter).text) for r in FIXED]
        outputs += [("fixed_steps", r, fill(text, path, r, counter)) for r in STEPS]
        for method, ratio, output in outputs:
            rows.append({"uid": q["uid"], "base_group_id": q["base_group_id"], "source_dataset": q["source_dataset"],
                         "method": method, "target_ratio": ratio, "actual_ratio": counter(output) / total,
                         "original_prompt": text, "compressed_prompt": output, "ground_truth_answer": q["ground_truth_answer"]})
    return pd.DataFrame(rows)


def ask_patiently(reader, text, waits=(30, 60, 120, 240), sleep=time.sleep, **options):
    """Wait out rate limits and dropped connections; stop on anything else."""
    answer = reader.ask(text, **options)
    for wait in waits:
        if answer["generation"]["status"] not in TRANSIENT:
            break
        sleep(wait)
        answer = reader.ask(text, retry_failed=True, **options)
    reader.stop_on(answer)
    return answer


def read(out, shard, limit_inr, config):
    table = pd.read_csv(out / "compressed.csv", keep_default_na=False, dtype={"ground_truth_answer": str})
    if shard.startswith("missing"):  # finish what the numbered shards left, on separate ledgers
        index, count = map(int, (shard.split(":") + ["0/1"])[1].split("/"))
        done = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*of*/responses.csv"))])
        done = set(zip(done.uid, done.method, done.target_ratio))
        part = table[[key not in done for key in zip(table.uid, table.method, table.target_ratio)]]
        uids = {uid: i for i, uid in enumerate(sorted(part.uid.unique(), key=lambda u: digest(["shard", u])))}
        part = part[part.uid.map(uids) % count == index]
        # Never "shard*of*": these folders must not count as finished numbered shards.
        name = "shard_missing" if count == 1 else f"shard_missing_{index}"
        return ask_all(out, part, out / name, shard, limit_inr, config)
    if shard == "rest":  # whatever every earlier folder left; run alone, after they stop
        folder = out / "shard_rest"
        done = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*/responses.csv")) if p.parent != folder])
        done = set(zip(done.uid, done.method, done.target_ratio))
        part = table[[key not in done for key in zip(table.uid, table.method, table.target_ratio)]]
        return ask_all(out, part, folder, shard, limit_inr, config)
    index, count = map(int, shard.split("/"))
    # Hash order mixes tasks evenly across shards.
    order = {uid: i for i, uid in enumerate(sorted(table.uid.unique(), key=lambda u: digest(["shard", u])))}
    part = table[table.uid.map(order) % count == index]
    part = part.iloc[part.uid.map(order).argsort(kind="stable")]
    ask_all(out, part, out / f"shard{index}of{count}", shard, limit_inr, config)


def ask_all(out, part, folder, shard, limit_inr, config):
    settings = json.loads(Path(config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = limit_inr
    folder.mkdir(parents=True, exist_ok=True)
    resume_manifest(folder / "responses.csv", {"stage": "v4_collect", "compressed": file_hash(out / "compressed.csv"),
                                               "shard": shard, "reader": settings["model"]})
    rows = []
    with open_reader({"output_dir": str(folder), "project_root": ".", "reader": settings}) as reader:
        for row in part.to_dict("records"):
            answer = ask_patiently(reader, row["compressed_prompt"])
            generation = answer["generation"]
            grade = grade_answer(generation["text"], row["ground_truth_answer"], row["original_prompt"])
            rows.append({k: row[k] for k in ("uid", "base_group_id", "source_dataset", "method", "target_ratio", "actual_ratio")}
                        | {"correct": bool(grade.correct and generation["status"] == "ok"),
                           "parsed": grade.status == "ok", "status": generation["status"]})
            atomic_csv(pd.DataFrame(rows), folder / "responses.csv")
    print("done", len(rows), "of", len(part))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compress", "read"])
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/v4_curve_dev"))
    ap.add_argument("--model-dir")
    ap.add_argument("--problems")
    ap.add_argument("--config", default="src/v3/configs/student.json")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-inr", type=float, default=100)
    args = ap.parse_args()
    if args.stage == "read":
        return read(args.output_dir, args.shard, args.limit_inr, args.config)
    from src.v4.risk import Scorer
    questions = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).to_dict("records")
    table = compress(questions, Scorer(args.model_dir), TokenCounter())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(table, args.output_dir / "compressed.csv")
    print(table.groupby(["method", "target_ratio"]).actual_ratio.agg(["size", "mean", "max"]).round(3).to_string())
    pair = table[table.target_ratio.isin(STEPS)].pivot(index="uid", columns=["target_ratio", "method"], values="compressed_prompt")
    for r in STEPS:
        print(f"{r}: 1B changes {(pair[r]['fixed'] != pair[r]['fixed_steps']).sum()} of {len(pair)} outputs")


if __name__ == "__main__":
    main()
