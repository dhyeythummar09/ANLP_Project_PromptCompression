"""Why do individually safe spans break the answer together? Part 4 of docs/paper_readers_plan.md.

    python -m src.analysis.put_back run --run outputs/readers/deepseek/joint --config <reader.json> \
        --problems <problems.csv> --shard 0/2 --limit-inr 15
    python -m src.analysis.put_back report --run outputs/readers/deepseek/joint
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.analysis.joint_deletion import delete_spans
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently


def broken_sets(joint):
    """All-safe sets that failed twice, as uid -> spans."""
    again = joint[joint.kind == "all_safe_recheck"].set_index("uid").correct.astype(bool)
    first = joint[(joint.kind == "all_safe") & ~joint.correct.astype(bool)]
    return {r.uid: [tuple(s) for s in json.loads(r.spans)] for r in first.itertuples() if not again[r.uid]}


def smallest_breaking_set(spans, right, rng):
    """Drop spans from the deletion for as long as the answer stays wrong."""
    left = list(spans)
    for span in rng.sample(spans, len(spans)):
        fewer = [s for s in left if s != span]
        if fewer and not right(fewer):
            left = fewer
    return left


def kind_of(repairs, count):
    share = repairs / count
    return "spread out" if not repairs else "specific facts" if share <= 0.25 else "general damage" if share > 0.5 else "mixed"


def run(args):
    joint = pd.read_csv(args.run / "responses.csv")
    problems = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    index, count = map(int, args.shard.split("/"))
    sets = dict(list(broken_sets(joint).items())[index::count])
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = args.limit_inr
    folder = args.run / f"put_back/shard{index}of{count}"
    folder.mkdir(parents=True, exist_ok=True)
    resume_manifest(folder / "sets.csv", {"stage": "put_back", "joint": file_hash(args.run / "responses.csv"),
                                          "shard": args.shard, "reader": settings["model"]})
    rows = []
    with open_reader({"output_dir": str(folder), "project_root": ".", "reader": settings}) as reader:
        for uid, spans in sets.items():
            p = problems.loc[uid]

            def right(deleted):
                generation = ask_patiently(reader, delete_spans(p.original_prompt, deleted))["generation"]
                grade = grade_answer(generation["text"], str(p.ground_truth_answer), p.original_prompt)
                return bool(grade.correct and generation["status"] == "ok")

            repairs = [s for s in spans if right([t for t in spans if t != s])]
            rng = random.Random(int(digest([42, "smallest", uid])[:16], 16))
            small = smallest_breaking_set(spans, right, rng)
            text = lambda group: json.dumps([p.original_prompt[s:e] for s, e in group], ensure_ascii=False)
            rows.append({"uid": uid, "spans": len(spans), "repairs": len(repairs), "reading": kind_of(len(repairs), len(spans)),
                         "smallest": len(small), "repair_text": text(repairs), "smallest_text": text(small),
                         "smallest_spans": json.dumps(small)})
            atomic_csv(pd.DataFrame(rows), folder / "sets.csv")
    print("done", len(rows))


def report(run):
    table = pd.concat([pd.read_csv(p) for p in sorted(run.glob("put_back/shard*/sets.csv"))], ignore_index=True)
    expected = len(broken_sets(pd.read_csv(run / "responses.csv")))
    if len(table) != expected or table.uid.duplicated().any():
        raise ValueError(f"Incomplete: {len(table)} of {expected} sets")
    result = {"sets": len(table), "reading": table.reading.value_counts().to_dict(),
              "median_repairing_spans": float(table.repairs.median()), "median_spans": float(table.spans.median()),
              "smallest_breaking_set": {str(k): int(v) for k, v in table.smallest.value_counts().sort_index().items()},
              "share_of_two_or_three": float(table.smallest.isin([2, 3]).mean())}
    atomic_csv(table, run / "put_back/sets.csv")
    atomic_json(run / "put_back/summary.json", result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--config")
    ap.add_argument("--problems")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-inr", type=float, default=15)
    args = ap.parse_args()
    run(args) if args.stage == "run" else report(args.run)


if __name__ == "__main__":
    main()
