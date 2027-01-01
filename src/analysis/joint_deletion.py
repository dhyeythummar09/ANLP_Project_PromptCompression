"""Do spans that are safe to delete one at a time stay safe when deleted together?

For each question the same reader is asked: the original, each candidate span
deleted alone, then sets of spans that each passed alone. Because every member
passed alone, independence predicts no failures beyond repeat-call noise.

Set kinds: ``joint`` draws k spans at random (the average case); ``repeat`` and
``sentence`` are pairs sharing the same text or the same sentence (linked spans);
``all_safe`` deletes every span that passed alone. Planned comparisons, fixed
before the full run: the all_safe failure rate, and linked minus random pairs
within question. Everything else is descriptive.

    python -m src.analysis.joint_deletion --consensus <consensus.csv> \
        --output-dir outputs/joint_deletion_v1 --dry-run
"""
import argparse
import json
import random
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.preparation.schema import attach_groups
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.utils.statistics import cluster_ci
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently

SIZES = (2, 4, 8)
LINKS = ("repeat", "sentence")
NUMERIC = {"gsm8k", "gsm_ic", "bbh_object_counting"}


def delete_spans(text, spans):
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + " " + text[end:]
    return re.sub(r"\s+([,.;:?!])", r"\1", re.sub(r"[ \t]+", " ", text)).strip()


def non_overlapping(spans, limit, rng):
    chosen = []
    for start, end in rng.sample(spans, len(spans)):
        if all(end <= s or start >= e for s, e in chosen):
            chosen.append((start, end))
        if len(chosen) == limit:
            break
    return sorted(chosen)


def link(text, a, b):
    """How two spans are linked: same wording, else same sentence, else not at all."""
    first, second = (re.sub(r"\W+", " ", text[s:e]).strip().lower() for s, e in (a, b))
    if first and first == second:
        return "repeat"
    between = text[min(a[1], b[1]):max(a[0], b[0])]
    # Spans may carry their own sentence end ("peaches."), so include the earlier one.
    left = text[slice(*min(a, b))].rstrip()
    crossed = re.search(r"[.!?][\"')]*\s|\n", between) or (
        left[-1:] in ".!?" and between[:1].isspace()) or "\n" in left
    return "none" if crossed else "sentence"


def select_questions(votes, problems, count, min_spans, pool_size, seed, exclude=()):
    """One question per family, balanced across datasets; only unanimous-safe spans."""
    votes = votes.copy()
    votes["uid"] = votes.source_dataset.astype(str) + "|" + votes.example_id.astype(str)
    votes = attach_groups(votes, problems)
    safe = votes[(votes.agreement_score.astype(float) == 0) & (votes.n_models_labeled.astype(int) >= 2)
                 & (votes.span_category != "distractor_context")]
    eligible = {}
    for uid, group in safe.groupby("uid"):
        rng = random.Random(int(digest([seed, uid])[:16], 16))
        spans = sorted({(int(s), int(e)) for s, e in zip(group.span_start, group.span_end)})
        pool = non_overlapping(spans, pool_size, rng)
        if len(pool) >= min_spans:
            row = group.iloc[0]
            eligible[uid] = {"uid": uid, "family": row.base_group_id, "source_dataset": row.source_dataset,
                             "question": row.original_prompt, "gold": str(row.ground_truth_answer), "pool": pool}
    queues = {}
    for uid in sorted(eligible, key=lambda u: digest([seed, u])):
        queues.setdefault(eligible[uid]["source_dataset"], []).append(eligible[uid])
    chosen, families = [], set(exclude)
    while len(chosen) < count and any(queues.values()):
        for dataset in sorted(queues):
            while queues[dataset]:
                question = queues[dataset].pop(0)
                if question["family"] not in families:
                    families.add(question["family"])
                    chosen.append(question)
                    break
            if len(chosen) == count:
                break
    return chosen


def planned_calls(questions, draws):
    """Upper bound: questions or spans that fail early only remove calls."""
    total = 0
    for q in questions:
        sets = sum(1 if k == len(q["pool"]) else draws for k in SIZES if k <= len(q["pool"]))
        links = [link(q["question"], a, b) for a, b in combinations(q["pool"], 2)]
        sets += sum(min(draws, links.count(kind)) for kind in LINKS) + 1
        total += 2 + len(q["pool"]) + sets * 2
    return total


def run_question(reader, q, draws, seed, grader=grade_answer):
    rows = []

    def ask(kind, spans, draw=0, replicate=None):
        text = delete_spans(q["question"], spans) if spans else q["question"]
        answer = ask_patiently(reader, text, replicate=replicate)
        generation = answer["generation"]
        grade = grader(generation["text"], q["gold"], q["question"])
        correct = bool(grade.correct and generation["status"] == "ok")
        rows.append({"uid": q["uid"], "family": q["family"], "source_dataset": q["source_dataset"],
                     "kind": kind, "k": len(spans), "draw": draw, "repeat": replicate is not None,
                     "link": link(q["question"], *spans) if len(spans) == 2 else "",
                     "removed": sum(e - s for s, e in spans) / len(q["question"]),
                     "spans": json.dumps(spans), "correct": correct, "parsed": grade.status == "ok",
                     "status": generation["status"]})
        return correct

    if not ask("original", []):
        return rows
    safe = [span for span in q["pool"] if ask("single", [span])]
    if not safe:
        return rows
    rng = random.Random(int(digest([seed, "sets", q["uid"]])[:16], 16))
    # Noise floor: a span that already passed alone, asked a second time.
    ask("single_recheck", [rng.choice(safe)], replicate=1)
    for k in SIZES:
        if k > len(safe):
            break
        seen = set()
        for draw in range(draws):
            members = tuple(sorted(rng.sample(safe, k)))
            if members in seen:
                continue
            seen.add(members)
            if not ask("joint", list(members), draw):
                ask("joint_recheck", list(members), draw, replicate=1)
    pairs = {kind: [] for kind in LINKS}
    for a, b in combinations(safe, 2):
        pairs.get(link(q["question"], a, b), []).append([a, b])
    for kind in LINKS:
        for draw, members in enumerate(rng.sample(pairs[kind], min(draws, len(pairs[kind])))):
            if not ask(kind, members, draw):
                ask(kind + "_recheck", members, draw, replicate=1)
    if len(safe) > 1 and not ask("all_safe", safe):
        ask("all_safe_recheck", safe, replicate=1)
    return rows


def failures(table, kind, group):
    """Family-clustered failure rate; 'reproducible' means both calls failed."""
    again = table[table.kind == kind + "_recheck"].set_index(["uid", "k", "draw"]).correct.to_dict()
    failed = (~group.correct.astype(bool)).astype(float)
    twice = [float(not c and not again.get((u, k, d), True))
             for u, k, d, c in zip(group.uid, group.k, group.draw, group.correct)]
    return {"sets": len(group), "families": int(group.family.nunique()), "failures": int(failed.sum()),
            "questions_with_failure": int(group.uid[failed > 0].nunique()),
            "failure_rate": float(failed.mean()),
            "failure_ci95": list(cluster_ci(failed.to_numpy(), group.family.to_numpy())),
            "reproducible_failure_rate": sum(twice) / len(twice),
            "failed_unparsed": int((~group.correct.astype(bool) & ~group.parsed.astype(bool)).sum()),
            "mean_text_removed": float(group.removed.mean())}


def paired_difference(table, kinds):
    """Linked-pair minus random-pair failure rate, within questions having both."""
    fail = table.assign(failed=(~table.correct.astype(bool)).astype(float))
    linked = fail[fail.kind.isin(kinds)].groupby("uid").failed.mean()
    chance = fail[(fail.kind == "joint") & (fail.k == 2)].groupby("uid").failed.mean()
    delta = (linked - chance).dropna()
    if delta.empty:
        return None
    family = table.drop_duplicates("uid").set_index("uid").family.loc[delta.index]
    return {"questions": len(delta), "difference": float(delta.mean()),
            "ci95": list(cluster_ci(delta.to_numpy(), family.to_numpy()))}


def summarize_part(table):
    noise, single = table[table.kind == "single_recheck"], table[table.kind == "single"]
    report = {"questions": int(table.uid.nunique()),
              "noise_floor": None if noise.empty else float(1 - noise.correct.mean()),
              "single_failure_rate": None if single.empty else float(1 - single.correct.mean()),
              "by_k": {int(k): failures(table, "joint", g) for k, g in table[table.kind == "joint"].groupby("k")}}
    for kind in (*LINKS, "all_safe"):
        group = table[table.kind == kind]
        report[kind] = None if group.empty else failures(table, kind, group)
    report["linked_minus_random_pairs"] = {"any": paired_difference(table, LINKS),
                                           **{kind: paired_difference(table, [kind]) for kind in LINKS}}
    return report


def summarize(table):
    """Overall, then split by answer format: a lucky guess hides failures in choice tasks."""
    numeric = table.source_dataset.isin(NUMERIC)
    return {**summarize_part(table),
            "by_answer_format": {name: summarize_part(part) for name, part in
                                 (("numeric", table[numeric]), ("choice", table[~numeric])) if len(part)}}


def merge(run, questions):
    parts = [pd.read_csv(p) for p in sorted(run.glob("shard*of*/responses.csv"))]
    table = pd.concat(parts, ignore_index=True)
    order = {q["uid"]: i for i, q in enumerate(questions)}
    if set(table.uid) != set(order) or table.duplicated(["uid", "kind", "k", "draw", "spans"]).any():
        raise ValueError(f"Shards incomplete or overlapping: {table.uid.nunique()} of {len(order)} questions")
    table = table.iloc[table.uid.map(order).argsort(kind="stable")]
    atomic_csv(table, run / "responses.csv")
    atomic_json(run / "summary.json", summarize(table))
    print(json.dumps(summarize(table), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consensus", required=True)
    ap.add_argument("--problems-file", help="Needed only if the consensus file lacks base_group_id")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--config", default="src/v3/configs/student.json", help="Source of the reader settings")
    ap.add_argument("--questions", type=int, default=150)
    ap.add_argument("--min-spans", type=int, default=8)
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--limit-inr", type=float, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-run", nargs="*", default=[], help="responses.csv of earlier runs; their families are skipped")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th question in its own folder and ledger")
    ap.add_argument("--merge", action="store_true", help="Join finished shard folders into one run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    votes = pd.read_csv(args.consensus, keep_default_na=False, dtype={"ground_truth_answer": str})
    problems = pd.read_csv(args.problems_file, keep_default_na=False) if args.problems_file else None
    seen = {f for path in args.exclude_run for f in pd.read_csv(path, dtype=str).family}
    questions = select_questions(votes, problems, args.questions, args.min_spans, args.pool, args.seed, seen)
    if not questions:
        raise ValueError("No question has enough unanimously safe, non-overlapping spans")
    if args.merge:
        return merge(Path(args.output_dir), questions)
    index, count = map(int, args.shard.split("/"))
    selection, questions = digest(questions), questions[index::count]
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = args.limit_inr
    print(json.dumps({"questions": len(questions), "max_calls": planned_calls(questions, args.draws),
                      "reader": settings["model"]["name"], "limit_inr": args.limit_inr,
                      "by_dataset": pd.Series([q["source_dataset"] for q in questions]).value_counts().to_dict()}, indent=2))
    if args.dry_run:
        return
    out = Path(args.output_dir) / (f"shard{index}of{count}" if count > 1 else "")
    out.mkdir(parents=True, exist_ok=True)
    resume_manifest(out / "responses.csv", {"stage": "joint_deletion", "consensus": file_hash(args.consensus),
        "selection": selection, "draws": args.draws, "seed": args.seed,
        "design": [*map(str, SIZES), *LINKS, "all_safe"], "excluded_families": sorted(seen), "reader": settings["model"],
        **({"shard": args.shard} if count > 1 else {})})
    config = {"output_dir": str(out), "project_root": ".", "reader": settings}
    rows = []
    with open_reader(config) as reader:
        for i, question in enumerate(questions, 1):
            rows += run_question(reader, question, args.draws, args.seed)
            atomic_csv(pd.DataFrame(rows), out / "responses.csv")
            if i % 10 == 0:
                print(f"{i}/{len(questions)} questions")
    atomic_json(out / "summary.json", summarize(pd.DataFrame(rows)))
    print(json.dumps(summarize(pd.DataFrame(rows)), indent=2))


if __name__ == "__main__":
    main()
