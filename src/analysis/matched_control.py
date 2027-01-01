"""Is deleting every individually safe span any safer than deleting random text?

For each ``all_safe`` deletion of a finished joint-deletion run, delete randomly
placed word-aligned pieces from the same question: same piece lengths in words,
same total amount of text (within TOLERANCE, dropping pieces if needed). Planned
comparison, fixed before the run: matched-random minus all_safe failure rate,
paired by question, family-clustered.

    python -m src.analysis.matched_control --run outputs/joint_deletion_v1 \
        --problems <problems.csv> --shard 0/3 --limit-inr 50
    python -m src.analysis.matched_control --run outputs/joint_deletion_v1 --report
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from src.analysis.joint_deletion import NUMERIC, delete_spans
from src.compressor.budget import words
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.utils.statistics import cluster_ci
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently

TOLERANCE = 0.03


def random_pieces(text, spans, rng, tries=300):
    """Randomly placed pieces matching ``spans`` in word lengths and total characters."""
    units = words(text)
    target = sum(e - s for s, e in spans)
    lengths = [max(1, sum(ws < e and we > s for ws, we, _ in units)) for s, e in spans]
    best = None
    while lengths:
        for _ in range(tries):
            order = rng.sample(lengths, len(lengths))
            free = len(units) - sum(order)
            if free < 0:
                break
            cuts = sorted(rng.randint(0, free) for _ in order)
            pieces, used = [], 0
            for cut, n in zip(cuts, order):
                first = cut + used
                pieces.append([units[first][0], units[first + n - 1][1]])
                used += n
            gap = abs(sum(e - s for s, e in pieces) - target) / target
            if best is None or gap < best[0]:
                best = (gap, pieces)
            if gap <= TOLERANCE:
                return pieces
        lengths.remove(rng.choice(lengths))
    return best[1]


def report(run):
    joint = pd.read_csv(run / "responses.csv")
    safe = joint[joint.kind == "all_safe"].set_index("uid")
    control = pd.concat([pd.read_csv(p) for p in sorted(run.glob("matched_control/shard*/responses.csv"))])
    if control.duplicated(["uid", "draw"]).any():
        raise ValueError("Shards overlap")
    per = control.assign(failed=~control.correct.astype(bool)).groupby("uid").agg(
        control=("failed", "mean"), removed=("removed", "mean"), draws=("failed", "size"))
    per = per.join(pd.DataFrame({"safe": ~safe.correct.astype(bool), "safe_removed": safe.removed,
                                 "family": safe.family, "source": safe.source_dataset}))

    def part(t):
        delta = (t.control - t.safe.astype(float)).to_numpy()
        return {"questions": len(t), "control_sets": int(t.draws.sum()),
                "all_safe_failure_rate": float(t.safe.mean()), "matched_random_failure_rate": float(t.control.mean()),
                "matched_random_ci95": list(cluster_ci(t.control.to_numpy(), t.family.to_numpy())),
                "difference": float(delta.mean()), "difference_ci95": list(cluster_ci(delta, t.family.to_numpy())),
                "text_removed": {"all_safe": float(t.safe_removed.mean()), "matched_random": float(t.removed.mean())}}
    numeric = per.source.isin(NUMERIC)
    result = {"expected_questions": len(safe), **part(per), "numeric": part(per[numeric]), "choice": part(per[~numeric])}
    atomic_json(run / "matched_control/summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--problems")
    ap.add_argument("--config", default="src/v3/configs/student.json")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-inr", type=float, default=50)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report(args.run)
    joint = pd.read_csv(args.run / "responses.csv")
    problems = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    tasks = []
    for row in joint[joint.kind == "all_safe"].itertuples():
        text, spans = problems.loc[row.uid, "original_prompt"], json.loads(row.spans)
        rng = random.Random(int(digest([args.seed, "matched", row.uid])[:16], 16))
        for draw in range(args.draws):
            tasks.append({"uid": row.uid, "family": row.family, "source_dataset": row.source_dataset, "draw": draw,
                          "safe_removed": row.removed, "spans": random_pieces(text, spans, rng)})
    index, count = map(int, args.shard.split("/"))
    order = {uid: i for i, uid in enumerate(dict.fromkeys(t["uid"] for t in tasks))}
    tasks = [t for t in tasks if order[t["uid"]] % count == index]
    for t in tasks:
        t["removed"] = sum(e - s for s, e in t["spans"]) / len(problems.loc[t["uid"], "original_prompt"])
    print(json.dumps({"shard": args.shard, "calls": len(tasks), "limit_inr": args.limit_inr,
                      "mean_removed": sum(t["removed"] for t in tasks) / len(tasks),
                      "all_safe_removed": sum(t["safe_removed"] for t in tasks) / len(tasks),
                      "worst_gap": max(abs(t["removed"] - t["safe_removed"]) for t in tasks)}))
    if args.dry_run:
        return
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = args.limit_inr
    out = args.run / f"matched_control/shard{index}of{count}"
    out.mkdir(parents=True, exist_ok=True)
    resume_manifest(out / "responses.csv", {"stage": "matched_control", "joint": file_hash(args.run / "responses.csv"),
        "tasks": digest(tasks), "reader": settings["model"]})
    rows = []
    with open_reader({"output_dir": str(out), "project_root": ".", "reader": settings}) as reader:
        for t in tasks:
            p = problems.loc[t["uid"]]
            answer = ask_patiently(reader, delete_spans(p.original_prompt, t["spans"]))
            generation = answer["generation"]
            grade = grade_answer(generation["text"], str(p.ground_truth_answer), p.original_prompt)
            rows.append({**t, "spans": json.dumps(t["spans"]), "parsed": grade.status == "ok",
                         "correct": bool(grade.correct and generation["status"] == "ok"), "status": generation["status"]})
            atomic_csv(pd.DataFrame(rows), out / "responses.csv")
    print("done", len(rows))


if __name__ == "__main__":
    main()
