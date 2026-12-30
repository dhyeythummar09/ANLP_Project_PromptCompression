"""Joint deletion on long prompts (HotpotQA); part 2 of docs/paper_readers_plan.md.

No span labels: the reader itself decides which sentences are safe alone.

    python -m src.analysis.long_prompts build --rows data/raw/hotpot
    python -m src.analysis.long_prompts run --config <reader.json> --output-dir <run> --shard 0/5 --limit-inr 40
    python -m src.analysis.long_prompts report --config <reader.json> --output-dir <run>
"""
import argparse
import json
import random
import re
from collections import Counter, namedtuple
from pathlib import Path

import pandas as pd

from src.analysis.answer_check import answers
from src.analysis.joint_deletion import delete_spans, run_question, summarize_part
from src.utils.answer_matching import extract_final_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.utils.statistics import cluster_ci
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently

SEED, POOL, DRAWS = 42, 24, 3
QUESTIONS = Path("data/processed/hotpot_20261230/questions.json")
Grade = namedtuple("Grade", "correct status exact")


def tokens(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in {"a", "an", "the"}]


def grade(output, gold, question=""):
    """Word F1 of at least .6 with the gold answer, and the same numbers."""
    answer = extract_final_answer(output)
    if not answer:
        return Grade(False, "empty_or_unresolved_final", False)
    a, g = tokens(answer), tokens(gold)
    shared = sum((Counter(a) & Counter(g)).values())
    numbers = lambda words: sorted(w for w in words if w[0].isdigit())
    close = shared > 0 and 2 * shared / (len(a) + len(g)) >= 0.6 and numbers(a) == numbers(g)
    return Grade(close, "ok", a == g)


def contains(output, gold):
    """Kinder check, added after reading DeepSeek's ten all-safe failures: one answer holds the other word for word."""
    a, g = tokens(extract_final_answer(output) or ""), tokens(gold)
    short, long = sorted((a, g), key=len)
    return bool(short) and any(long[i:i + len(short)] == short for i in range(len(long) - len(short) + 1))


def build(folder):
    rows = {}
    for path in sorted(folder.glob("rows_*.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            if item["truncated_cells"]:
                raise ValueError(f"Truncated row in {path}")
            rows[item["row"]["id"]] = item["row"]
    questions = []
    for uid in sorted(rows, key=lambda u: digest([SEED, u])):
        row = rows[uid]
        if row["type"] != "bridge" or row["answer"].strip().lower() in {"yes", "no"}:
            continue
        text, sentences = "Paragraphs:\n", []
        for title, paragraph in zip(row["context"]["title"], row["context"]["sentences"]):
            text += f"[{title}]"
            for sentence in filter(None, map(str.strip, paragraph)):
                sentence = re.sub(r"\s+", " ", sentence)
                text += " "
                sentences.append([len(text), len(text) + len(sentence)])
                text += sentence
            text += "\n"
        ask = f"Question: {row['question'].strip()}\nAnswer with a short phrase."
        if len(sentences) >= POOL:
            pool = sorted(random.Random(int(digest([SEED, "pool", uid])[:16], 16)).sample(sentences, POOL))
            questions.append({"uid": uid, "family": uid, "source_dataset": "hotpotqa", "question": text + "\n" + ask,
                              "ask": ask, "gold": row["answer"], "pool": pool, "sentences": sentences})
    QUESTIONS.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(QUESTIONS, questions)
    print(len(rows), "rows,", len(questions), "questions, mean words",
          round(sum(len(q["question"].split()) for q in questions) / len(questions)), "mean sentences",
          round(sum(len(q["sentences"]) for q in questions) / len(questions), 1))


def random_sentences(sentences, target, rng, tries=500):
    """Whole sentences whose total length is as close as possible to ``target``."""
    best = None
    for _ in range(tries):
        chosen, used = [], 0
        for s, e in rng.sample(sentences, len(sentences)):
            if abs(used + e - s - target) < abs(used - target):
                chosen.append([s, e])
                used += e - s
        if best is None or abs(used - target) < best[0]:
            best = (abs(used - target), sorted(chosen))
        if best[0] <= 0.01 * target:
            break
    return best[1]


def run(config, out, shard, limit_inr, wanted, screened):
    index, count = map(int, shard.split("/"))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))[index::count][:screened // count]
    settings = json.loads(Path(config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = limit_inr
    folder = out / f"shard{index}of{count}"
    folder.mkdir(parents=True, exist_ok=True)
    resume_manifest(folder / "responses.csv", {"stage": "long_prompts", "questions": file_hash(QUESTIONS), "shard": shard,
                                               "wanted": wanted, "screened": screened, "reader": settings["model"]})
    rows, used = [], 0
    with open_reader({"output_dir": str(folder), "project_root": ".", "reader": settings}) as reader:
        for q in questions:
            if used == wanted // count:
                break
            q["pool"] = [tuple(span) for span in q["pool"]]
            base = {"uid": q["uid"], "family": q["family"], "source_dataset": q["source_dataset"], "draw": 0, "repeat": False, "link": ""}

            def ask(kind, text, spans, draw=0):
                generation = ask_patiently(reader, text)["generation"]
                g = grade(generation["text"], q["gold"])
                rows.append({**base, "kind": kind, "k": len(spans), "draw": draw, "spans": json.dumps(spans),
                             "removed": sum(e - s for s, e in spans) / len(q["question"]), "correct": g.correct and generation["status"] == "ok",
                             "parsed": g.status == "ok", "status": generation["status"], "exact": g.exact})
                return rows[-1]["correct"]

            if not ask("closed_book", q["ask"], []):
                exact = []
                new = run_question(reader, q, DRAWS, SEED, lambda *a: exact.append(grade(*a)) or exact[-1])
                rows += [{**r, "exact": g.exact} for r, g in zip(new, exact, strict=True)]
                used += bool(new[0]["correct"])
                for r in [r for r in new if r["kind"] == "all_safe"]:
                    spans = json.loads(r["spans"])
                    rng = random.Random(int(digest([SEED, "control", q["uid"]])[:16], 16))
                    for draw in range(DRAWS):
                        chosen = random_sentences(q["sentences"], sum(e - s for s, e in spans), rng)
                        ask("matched_random", delete_spans(q["question"], chosen), chosen, draw)
            atomic_csv(pd.DataFrame(rows), folder / "responses.csv")
    print("done", used, "usable of", len({r["uid"] for r in rows}), "screened,", len(rows), "answers")


def control_gap(table):
    safe = table[table.kind == "all_safe"].set_index("uid")
    control = table[table.kind == "matched_random"].groupby("uid").agg(correct=("correct", "mean"), removed=("removed", "mean"))
    both = safe.join(control.add_suffix("_control"), how="inner")
    fail, random_fail = 1 - both.correct.astype(float), 1 - both.correct_control
    return {"questions": len(both), "all_safe_failure_rate": float(fail.mean()), "matched_random_failure_rate": float(random_fail.mean()),
            "difference": float((random_fail - fail).mean()), "ci95": list(cluster_ci((random_fail - fail).to_numpy(), both.family.to_numpy())),
            "text_removed": {"all_safe": float(both.removed.mean()), "matched_random": float(both.removed_control.mean())}}


def report(out, config):
    table = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*of*/responses.csv"))], ignore_index=True)
    if table.duplicated(["uid", "kind", "k", "draw", "spans"]).any():
        raise ValueError("Shards overlap")
    find, questions = answers(out, config), {q["uid"]: q for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))}

    def kinder(r):
        q, spans = questions[r.uid], json.loads(r.spans)
        text = q["ask"] if r.kind == "closed_book" else delete_spans(q["question"], spans) if spans else q["question"]
        got = find(text, 1 if r.repeat else None)
        return bool(r.correct or (got["status"] == "ok" and contains(got["text"], q["gold"])))
    table["kinder"] = [kinder(r) for r in table.itertuples()]
    screen = table[table.kind == "closed_book"]
    result = {"screened": len(screen), "right_without_paragraphs": int(screen.correct.sum()),
              "right_with_paragraphs": int(table[table.kind == "original"].correct.sum())}
    for name, column in (("main", "correct"), ("exact_match_check", "exact"), ("kinder_check", "kinder")):
        part = table.assign(correct=table[column].astype(bool))
        if name == "exact_match_check":  # only questions answered in exactly the gold words to begin with
            start = part[(part.kind == "original") & part.correct].uid
            part = part[part.uid.isin(start)]
        result[name] = {**summarize_part(part[~part.kind.isin(["closed_book", "matched_random"])]), "control": control_gap(part)}
    atomic_csv(table, out / "responses.csv")
    atomic_json(out / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "run", "report"])
    ap.add_argument("--rows", type=Path, default=Path("data/raw/hotpot"))
    ap.add_argument("--config")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-inr", type=float, default=40)
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--screened", type=int, default=640)
    args = ap.parse_args()
    if args.stage == "build":
        build(args.rows)
    elif args.stage == "run":
        run(args.config, args.output_dir, args.shard, args.limit_inr, args.questions, args.screened)
    else:
        report(args.output_dir, args.config)


if __name__ == "__main__":
    main()
