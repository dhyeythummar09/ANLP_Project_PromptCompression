"""Does length alone remove the joint-deletion effect? See docs/paper_padding_plan.md.

The short questions of a finished joint-deletion run, each behind ten unrelated
HotpotQA paragraphs. Only spans of the question are deleted.

    python -m src.analysis.padded_prompts run --joint outputs/readers/deepseek/joint --problems <problems.csv> \
        --config <reader.json> --output-dir <run> --shard 0/12 --limit-inr 10
    python -m src.analysis.padded_prompts report --joint outputs/readers/deepseek/joint --problems <problems.csv> --output-dir <run>
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd

from src.analysis.answer_check import answers, kind_grade
from src.analysis.joint_deletion import NUMERIC, delete_spans
from src.analysis.long_prompts import QUESTIONS
from src.analysis.matched_control import random_pieces
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.utils.statistics import cluster_ci
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently

SEED, DRAWS = 44, 3


def load_questions(joint, problems, hotpot):
    """Every question answered in full in the short run, with its spans and its own padding."""
    table = pd.read_csv(joint / "responses.csv")
    texts = pd.read_csv(problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    spans = lambda uid, kind: [tuple(s) for raw in table[(table.uid == uid) & (table.kind == kind)].spans
                               for s in json.loads(raw)]
    paddings = sorted(hotpot, key=lambda q: digest([SEED, q["uid"]]))
    right = table[(table.kind == "original") & table.correct.astype(bool)]
    if len(right) > len(paddings):
        raise ValueError("Not enough padding texts")
    questions = []
    for row, padding in zip(right.itertuples(), paddings):
        body = padding["question"]
        questions.append({"uid": row.uid, "family": row.family, "source_dataset": row.source_dataset,
                          "text": texts.loc[row.uid, "original_prompt"], "gold": str(texts.loc[row.uid, "ground_truth_answer"]),
                          "pool": spans(row.uid, "single"), "short_safe": spans(row.uid, "all_safe"),
                          "padding_uid": padding["uid"], "prefix": body[:body.rindex("Question: ")] + "Question: "})
    return questions


def prompt(q, spans):
    """Padding stays byte-identical; only the question loses text."""
    return q["prefix"] + (delete_spans(q["text"], spans) if spans else q["text"])


def run_question(ask_reader, q):
    rows = []

    def ask(kind, spans, draw=0, replicate=None):
        generation = ask_reader(prompt(q, spans), replicate)
        grade = grade_answer(generation["text"], q["gold"], q["text"])
        ok = generation["status"] == "ok"
        rows.append({"uid": q["uid"], "family": q["family"], "source_dataset": q["source_dataset"], "kind": kind,
                     "k": len(spans), "draw": draw, "repeat": replicate is not None, "spans": json.dumps(spans),
                     "removed": sum(e - s for s, e in spans) / len(q["text"]), "correct": bool(ok and grade.correct),
                     "lenient": bool(ok and kind_grade(generation["text"], q["gold"], q["text"])),
                     "parsed": grade.status == "ok", "status": generation["status"]})
        return rows[-1]["correct"]

    if not ask("original", []):
        return rows
    safe = [span for span in q["pool"] if ask("single", [span])]
    rng = random.Random(int(digest([SEED, "sets", q["uid"]])[:16], 16))
    if safe:
        ask("single_recheck", [rng.choice(safe)], replicate=1)
    if len(safe) > 1:
        if not ask("all_safe", safe):
            ask("all_safe_recheck", safe, replicate=1)
        for draw in range(DRAWS):
            ask("matched_random", random_pieces(q["text"], safe, rng), draw)
    if q["short_safe"]:
        ask("short_safe", q["short_safe"])  # the cache answers for free when the two sets agree
    return rows


def leftovers(folder, questions):
    """Questions no numbered shard finished, and the answers already paid for."""
    done = {uid for p in folder.glob("shard*of*/responses.csv") for uid in pd.read_csv(p).uid}
    return [q for q in questions if q["uid"] not in done], sorted(folder.glob("shard*of*/reader/cache/*.json"))


def run(args):
    rest = args.shard.startswith("rest:")
    index, count = map(int, args.shard.removeprefix("rest:").split("/"))
    questions = load_questions(args.joint, args.problems, json.loads(QUESTIONS.read_text(encoding="utf-8")))
    selection, paid = digest(questions), []
    if rest:
        questions, paid = leftovers(args.output_dir, questions)
    questions = questions[index::count]
    words = [len(prompt(q, []).split()) for q in questions]
    print(json.dumps({"questions": len(questions), "max_calls": sum(len(q["pool"]) + 8 for q in questions),
                      "mean_words": sum(words) / len(words), "limit_inr": args.limit_inr}))
    if args.dry_run:
        return
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = args.limit_inr
    folder = args.output_dir / f"{'rest' if rest else 'shard'}{index}of{count}"
    (folder / "reader/cache").mkdir(parents=True, exist_ok=True)
    for path in paid:
        if json.loads(path.read_text(encoding="utf-8"))["generation"]["status"] in {"ok", "truncated", "empty_response"}:
            shutil.copy(path, folder / "reader/cache" / path.name)
    resume_manifest(folder / "responses.csv", {"stage": "padded_prompts", "joint": file_hash(args.joint / "responses.csv"),
                                               "selection": selection, "shard": args.shard, "reader": settings["model"]})
    rows = []
    with open_reader({"output_dir": str(folder), "project_root": ".", "reader": settings}) as reader:
        for i, q in enumerate(questions, 1):
            rows += run_question(lambda text, replicate: ask_patiently(reader, text, replicate=replicate)["generation"], q)
            atomic_csv(pd.DataFrame(rows), folder / "responses.csv")
            print(f"{i}/{len(questions)} questions, {len(rows)} answers", flush=True)
    print("done")


def compare(padded, short, column):
    """Failure rates by question; every difference is paired and family-clustered."""
    fail = lambda t, kind: 1 - t[t.kind == kind].groupby("uid")[column].mean().astype(float)
    family = pd.concat([padded, short]).drop_duplicates("uid").set_index("uid").family

    def rate(values):
        return {"questions": len(values), "rate": float(values.mean()),
                "ci95": list(cluster_ci(values.to_numpy(), family[values.index].to_numpy()))}

    def gap(a, b):
        both = pd.concat([a, b], axis=1, join="inner", keys=["a", "b"])
        return {"first": float(both.a.mean()), "second": float(both.b.mean()),
                "first_only": int(((both.a == 1) & (both.b == 0)).sum()), "second_only": int(((both.a == 0) & (both.b == 1)).sum()),
                **rate(both.a - both.b)}
    safe, before = fail(padded, "all_safe"), fail(short, "all_safe")
    return {"all_safe": rate(safe), "matched_random": rate(fail(padded, "matched_random")),
            "random_minus_all_safe": gap(fail(padded, "matched_random"), safe),
            "padded_minus_short": gap(safe, before),
            "same_words_padded_minus_short": gap(fail(padded, "short_safe"), before)}


def summarize(padded, short):
    noise, single = padded[padded.kind == "single_recheck"], padded[padded.kind == "single"]
    safe = padded[padded.kind == "all_safe"]
    again = padded[padded.kind == "all_safe_recheck"]
    result = {"asked": int(padded.uid.nunique()), "right_in_full": int(padded[padded.kind == "original"].correct.sum()),
              "single_failure_rate": float(1 - single.correct.mean()), "repeat_calls": len(noise),
              "repeat_call_failure_rate": float(1 - noise.correct.mean()),
              "all_safe_failed_twice": int((~again.correct.astype(bool)).sum()), "all_safe_failed": int((~safe.correct.astype(bool)).sum()),
              "text_removed_from_question": float(safe.removed.mean()),
              "strict": compare(padded, short, "correct"), "lenient": compare(padded, short, "lenient")}
    result["holds"] = result["strict"]["all_safe"]["ci95"][0] > result["repeat_call_failure_rate"]
    result["by_format"] = {name: compare(padded[mask(padded)], short[mask(short)], "correct") for name, mask in
                           (("numeric", lambda t: t.source_dataset.isin(NUMERIC)), ("choice", lambda t: ~t.source_dataset.isin(NUMERIC)))}
    return result


def report(args):
    padded = pd.concat([pd.read_csv(p) for p in sorted(args.output_dir.glob("*of*/responses.csv"))], ignore_index=True)
    if padded.duplicated(["uid", "kind", "draw", "spans"]).any():
        raise ValueError("Shards overlap")
    short = pd.read_csv(args.joint / "responses.csv")
    short = short[short.kind == "all_safe"].copy()
    texts = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    find = answers(args.joint, args.config)

    def lenient(r):
        q = texts.loc[r.uid]
        got = find(delete_spans(q.original_prompt, json.loads(r.spans)))
        return bool(got["status"] == "ok" and kind_grade(got["text"], str(q.ground_truth_answer), q.original_prompt))
    short["lenient"] = [lenient(r) for r in short.itertuples()]
    short = short[short.uid.isin(padded.uid)]
    result = summarize(padded, short)
    atomic_csv(padded, args.output_dir / "responses.csv")
    atomic_json(args.output_dir / "summary.json", result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--joint", type=Path, required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--config", default="src/v3/configs/reader_deepseek.json")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shard", default="0/1", help="i/n, or rest:i/n for what stopped shards left, once they have all ended")
    ap.add_argument("--limit-inr", type=float, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    (run if args.stage == "run" else report)(args)


if __name__ == "__main__":
    main()
