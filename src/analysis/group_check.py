"""Does checking the deletions as a group fix joint deletion, also for another reader?
Part 2 of docs/paper_last_runs_plan.md.

    python -m src.analysis.group_check search --owner <joint run> --config <owner reader> --problems <problems.csv>
    python -m src.analysis.group_check transfer --owner <joint run> --other <joint run> --config <other reader> --problems <problems.csv>
    python -m src.analysis.group_check report --runs <joint run A> <joint run B> --configs <reader A> <reader B> --problems <problems.csv>
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.joint_deletion import delete_spans
from src.analysis.answer_check import answers, kind_grade
from src.utils.answer_matching import grade_answer
from src.utils.artifacts import atomic_csv, atomic_json, digest, file_hash, resume_manifest
from src.utils.statistics import cluster_ci
from src.v3.reader import open_reader
from src.v4.collect import ask_patiently

DRAWS = 3


def as_spans(text):
    return [tuple(s) for s in json.loads(text)]


def all_safe(run):
    joint = pd.read_csv(run / "responses.csv")
    table = joint[joint.kind == "all_safe"].set_index("uid")
    return table.assign(correct=table.correct.astype(bool), spans=table.spans.map(as_spans))


def needed_back(spans, right, rng):
    """Fewest pieces (by bisection) whose return makes the answer right. ``right`` takes the deleted pieces.

    Deleting all of ``spans`` is known to be wrong and deleting none is known to be right."""
    pool, back = rng.sample(spans, len(spans)), []

    def fixed_by(returned):
        return right([s for s in spans if s not in returned])

    while pool:
        low, high = 0, len(pool)  # returning pool[:low] is not enough, pool[:high] is
        while high - low > 1:
            middle = (low + high) // 2
            if fixed_by(back + pool[:middle]):
                high = middle
            else:
                low = middle
        back, pool = back + [pool[high - 1]], pool[:high - 1]
        # With nothing left before it, the last check already was this exact prompt.
        if not pool or fixed_by(back):
            break
    return back


def unchecked_back(spans, back, rng, draws=DRAWS):
    """Random pieces to return: at least as many, and at least as much text, as the checked ones."""
    size, chosen = sum(e - s for s, e in back), []
    for _ in range(200):
        returned = []
        for span in rng.sample(spans, len(spans)):
            if len(returned) >= len(back) and sum(e - s for s, e in returned) >= size:
                break
            returned.append(span)
        if sorted(returned) not in chosen:
            chosen.append(sorted(returned))
        if len(chosen) == draws:
            break
    return chosen


def make_reader(config, limit_inr, folder):
    settings = json.loads(Path(config).read_text(encoding="utf-8"))["reader"]
    settings["limit_inr"] = limit_inr
    return settings, open_reader({"output_dir": str(folder), "project_root": ".", "reader": settings})


def judge(reader, problem, deleted):
    generation = ask_patiently(reader, delete_spans(problem.original_prompt, deleted))["generation"]
    grade = grade_answer(generation["text"], str(problem.ground_truth_answer), problem.original_prompt)
    return bool(grade.correct and generation["status"] == "ok"), generation["status"]


def search(args, problems):
    sets = all_safe(args.owner)
    broken = sets[~sets.correct]
    index, count = map(int, args.shard.split("/"))
    broken = broken.iloc[index::count]
    folder = args.owner / f"group_check/search/shard{index}of{count}"
    folder.mkdir(parents=True, exist_ok=True)
    settings, opened = make_reader(args.config, args.limit_inr, folder)
    resume_manifest(folder / "fixes.csv", {"stage": "group_search", "joint": file_hash(args.owner / "responses.csv"),
                                           "shard": args.shard, "reader": settings["model"]})
    rows = []
    with opened as reader:
        for uid, row in broken.iterrows():
            asked = []

            def right(deleted):
                asked.append(1)
                return judge(reader, problems.loc[uid], deleted)[0]

            rng = random.Random(int(digest([42, "group_check", uid])[:16], 16))
            back = needed_back(row.spans, right, rng)
            rows.append({"uid": uid, "family": row.family, "source_dataset": row.source_dataset, "pieces": len(row.spans),
                         "returned": len(back), "checks": len(asked), "spans": json.dumps(row.spans), "back": json.dumps(sorted(back))})
            atomic_csv(pd.DataFrame(rows), folder / "fixes.csv")
    print("done", len(rows))


def fixes(run):
    table = pd.concat([pd.read_csv(p) for p in sorted(run.glob("group_check/search/shard*/fixes.csv"))], ignore_index=True)
    expected = int((~all_safe(run).correct).sum())
    if len(table) != expected or table.uid.duplicated().any():
        raise ValueError(f"Search incomplete: {len(table)} of {expected}")
    return table.set_index("uid")


def transfer_tasks(owner, other):
    """What the other reader is asked. The unchanged prompts come last, so a stop hits only a secondary number."""
    theirs = pd.read_csv(other / "responses.csv")
    able = set(theirs[(theirs.kind == "original") & theirs.correct.astype(bool)].uid)
    fixed, tasks, unchanged = fixes(owner), [], []
    for uid, row in all_safe(owner).iterrows():
        if uid not in able:
            continue
        base = {"uid": uid, "family": row.family, "source_dataset": row.source_dataset}
        if uid not in fixed.index:
            unchanged.append({**base, "arm": "unbroken", "draw": 0, "deleted": row.spans})
            continue
        back = as_spans(fixed.loc[uid].back)
        rng = random.Random(int(digest([43, "group_check", uid])[:16], 16))
        arms = [("all_safe", 0, []), ("checked", 0, back)]
        arms += [("unchecked", d, group) for d, group in enumerate(unchecked_back(row.spans, back, rng))]
        tasks += [{**base, "arm": arm, "draw": d, "deleted": [s for s in row.spans if s not in group]} for arm, d, group in arms]
    known = theirs[theirs.kind == "all_safe"].set_index("uid")
    for t in tasks + unchanged:
        same = t["uid"] in known.index and as_spans(known.loc[t["uid"]].spans) == t["deleted"]
        t["reused"] = bool(same)
        t["known"] = bool(known.loc[t["uid"]].correct) if same else None
    return tasks + unchanged


def transfer(args, problems):
    index, count = map(int, args.shard.split("/"))
    tasks = transfer_tasks(args.owner, args.other)
    order = {uid: i for i, uid in enumerate(dict.fromkeys(t["uid"] for t in tasks))}
    tasks = [t for t in tasks if order[t["uid"]] % count == index]
    folder = args.owner / f"group_check/transfer/shard{index}of{count}"
    folder.mkdir(parents=True, exist_ok=True)
    settings, opened = make_reader(args.config, args.limit_inr, folder)
    resume_manifest(folder / "responses.csv", {"stage": "group_transfer", "tasks": digest(tasks), "reader": settings["model"]})
    rows = []
    with opened as reader:
        for t in tasks:
            problem = problems.loc[t["uid"]]
            correct, status = (t["known"], "ok") if t["reused"] else judge(reader, problem, t["deleted"])
            rows.append({k: t[k] for k in ("uid", "family", "source_dataset", "arm", "draw", "reused")}
                        | {"removed": sum(e - s for s, e in t["deleted"]) / len(problem.original_prompt),
                           "correct": correct, "status": status})
            atomic_csv(pd.DataFrame(rows), folder / "responses.csv")
    print("done", len(rows))


def rate(values, families):
    values = np.asarray(values, float)
    return {"rate": float(values.mean()), "ci95": list(cluster_ci(values, np.asarray(families)))}


def compare(table):
    """Failure rates per broken prompt on the other reader; unchecked draws are averaged first."""
    failed = table.assign(failed=(~table.correct.astype(bool)).astype(float))
    key = ["direction", "uid"]
    wide = failed[failed.arm != "unbroken"].pivot_table(index=key, columns="arm", values="failed", aggfunc="mean")
    kept = failed[failed.arm != "unbroken"].pivot_table(index=key, columns="arm", values="removed", aggfunc="mean")
    family = failed.drop_duplicates(key).set_index(key).family
    groups = family.loc[wide.index]
    result = {"prompts": len(wide), "families": int(groups.nunique()),
              "failure_rate": {arm: rate(wide[arm], groups) for arm in ("all_safe", "checked", "unchecked")},
              "text_removed": {arm: float(kept[arm].mean()) for arm in ("all_safe", "checked", "unchecked")},
              "unchecked_minus_checked": rate(wide.unchecked - wide.checked, groups),
              "all_safe_minus_checked": rate(wide.all_safe - wide.checked, groups)}
    rest = failed[failed.arm == "unbroken"].set_index(key).failed
    before, after = pd.concat([wide.all_safe, rest]), pd.concat([wide.checked, rest])
    groups = family.loc[before.index]
    result["over_all_prompts"] = {"prompts": len(before), "before": rate(before, groups), "after": rate(after, groups),
                                  "gain": rate(before - after, groups)}
    return result


def regrade(owner, other, config, tasks, problems):
    """The kinder grade of every transfer answer, looked up in the saved generations."""
    finders = [answers(folder, config) for folder in (owner / "group_check/transfer", other)]
    result = {}
    for t in tasks:
        problem = problems.loc[t["uid"]]
        text = delete_spans(problem.original_prompt, t["deleted"])
        for find in finders:
            try:
                got = find(text)
                break
            except KeyError:
                continue
        else:
            raise ValueError(f"No saved answer for {t['uid']}")
        result[t["uid"], t["arm"], t["draw"]] = bool(
            got["status"] == "ok" and kind_grade(got["text"], str(problem.ground_truth_answer), problem.original_prompt))
    return result


def touches_options(spans, question):
    """Did the all-safe deletion cut into the listed answers?"""
    start = question.find("Options:")
    return start >= 0 and any(end > start for _, end in spans)


def report(runs, out, problems, configs=None):
    parts, searches = [], {}
    for owner, other in (runs, runs[::-1]):
        fixed, tasks, sets = fixes(owner), transfer_tasks(owner, other), all_safe(owner)
        table = pd.concat([pd.read_csv(p) for p in sorted(owner.glob("group_check/transfer/shard*/responses.csv"))])
        if len(table) != len(tasks) or table.duplicated(["uid", "arm", "draw"]).any():
            raise ValueError(f"Transfer incomplete for {owner}: {len(table)} of {len(tasks)}")
        name = owner.parent.name
        table["options"] = [touches_options(sets.loc[u].spans, problems.loc[u].original_prompt) for u in table.uid]
        if configs:
            kinder = regrade(owner, other, configs[runs.index(other)], tasks, problems)
            table["kinder"] = [kinder[key] for key in zip(table.uid, table.arm, table.draw)]
        parts.append(table.assign(direction=name))
        searches[name] = {"broken": len(fixed), "median_pieces": float(fixed.pieces.median()),
                          "returned": {str(k): int(v) for k, v in fixed.returned.value_counts().sort_index().items()},
                          "mean_checks": float(fixed.checks.mean())}
    table = pd.concat(parts, ignore_index=True)
    result = {"search": searches, "pooled": compare(table),
              "from": {name: compare(part) for name, part in table.groupby("direction")}}
    result["options_untouched"] = compare(table[~table.options]) if (~table.options).any() else None
    if configs:
        result["kinder_grading"] = compare(table.assign(correct=table.kinder))
    atomic_json(out, result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["search", "transfer", "report"])
    ap.add_argument("--owner", type=Path)
    ap.add_argument("--other", type=Path)
    ap.add_argument("--runs", type=Path, nargs=2)
    ap.add_argument("--config")
    ap.add_argument("--configs", nargs=2, help="report: reader configs in the order of --runs")
    ap.add_argument("--problems")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-inr", type=float, default=15)
    ap.add_argument("--record", type=Path, default=Path("results/paper/readers/group_check.json"))
    args = ap.parse_args()
    problems = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    if args.stage == "report":
        return report(args.runs, args.record, problems, args.configs)
    (search if args.stage == "search" else transfer)(args, problems)


if __name__ == "__main__":
    main()
