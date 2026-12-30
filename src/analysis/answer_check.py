"""Do joint-deletion failures survive a kinder reading of the answers?

Added on 30 December 2026 after seeing that some DeepSeek answers were right but worded
in a way the strict grader rejects ("Yes, you return to the starting point"), and that
some answers were cut off at the length limit. The strict grade stays the main one.
``kind`` also accepts an answer that starts with the right letter, yes/no or number.
``cut-off dropped`` leaves out sets whose answer was cut off or empty.

    python -m src.analysis.answer_check --run outputs/readers/deepseek/joint --config src/v3/configs/reader_deepseek.json --problems <problems.csv>
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.analysis.joint_deletion import delete_spans
from src.compressor.evaluate import PROMPT_TEMPLATE
from src.inference.client import generation_config
from src.utils.answer_matching import extract_final_answer, grade_answer
from src.utils.artifacts import atomic_json, digest
from src.utils.statistics import cluster_ci

LEADS = (r"\(([A-Z])\)", r"(yes|no|valid|invalid)\b", r"[$]?(-?\d[\d,]*(?:\.\d+)?)(?![\d/:.]*\d)")


def kind_grade(output, gold, question):
    """Strict grade first; else compare only the leading letter, yes/no or number."""
    strict = grade_answer(output, gold, question)
    if strict.status == "ok":
        return strict.correct
    answer = (extract_final_answer(output) or "").strip()
    if len(set(re.findall(r"\(([A-Z])\)", answer))) > 1 or re.search(r"\bor\b", answer, re.I):
        return False  # a hedge is not an answer
    for lead in LEADS:
        want, got = re.fullmatch(lead, gold.strip(), re.I), re.match(lead, answer, re.I)
        if want and got:
            same = lambda m: m.group(1).replace(",", "").lower()
            try:
                return float(same(want)) == float(same(got))
            except ValueError:
                return same(want) == same(got)
    return False


def answers(run, config):
    """Every saved generation of a run, by the reader's own cache key."""
    settings = json.loads(Path(config).read_text(encoding="utf-8"))["reader"]["model"]
    identity = digest({"generation": generation_config(settings), "wrapper": PROMPT_TEMPLATE})
    files = {p.stem: p for p in run.glob("**/reader/cache/*.json")}

    def find(text, replicate=None):
        key = digest({"reader": identity, "query": PROMPT_TEMPLATE.format(question=text), "replicate": replicate})
        return json.loads(files[key].read_text(encoding="utf-8"))["generation"]
    return find


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--problems", required=True)
    args = ap.parse_args()
    find = answers(args.run, args.config)
    problems = pd.read_csv(args.problems, keep_default_na=False, dtype={"ground_truth_answer": str}).set_index("uid")
    joint = pd.read_csv(args.run / "responses.csv")
    parts = [joint[joint.kind == "all_safe"].assign(arm="all_safe")]
    parts += [pd.read_csv(p).assign(arm="matched_random") for p in sorted(args.run.glob("matched_control/shard*/responses.csv"))]
    table = pd.concat(parts, ignore_index=True)
    texts = [problems.loc[r.uid] for r in table.itertuples()]
    got = [find(delete_spans(p.original_prompt, json.loads(s))) for p, s in zip(texts, table.spans)]
    table["strict"] = table.correct.astype(bool)
    table["kind_ok"] = [bool(g["status"] == "ok" and kind_grade(g["text"], str(p.ground_truth_answer), p.original_prompt)) for g, p in zip(got, texts)]
    table["cut"] = [g["status"] != "ok" for g in got]
    result = {"answers": {a: {"sets": len(t), "cut_off": int(t.cut.sum()), "strict_failures": int((~t.strict).sum()),
                              "kind_failures": int((~t.kind_ok).sum())} for a, t in table.groupby("arm")}}
    for name, column, rows in (("strict", "strict", table), ("kind", "kind_ok", table), ("kind_cut_off_dropped", "kind_ok", table[~table.cut])):
        fail = rows.assign(fail=(~rows[column]).astype(float)).groupby(["arm", "uid"]).fail.mean().unstack(0)
        family = table.drop_duplicates("uid").set_index("uid").family
        safe = fail.all_safe.dropna()
        block = {"all_safe": float(safe.mean()), "all_safe_ci95": list(cluster_ci(safe.to_numpy(), family[safe.index].to_numpy()))}
        if "matched_random" in fail:
            both = fail.dropna()
            gap = both.matched_random - both.all_safe
            block |= {"matched_random": float(both.matched_random.mean()), "difference": float(gap.mean()),
                      "difference_ci95": list(cluster_ci(gap.to_numpy(), family[both.index].to_numpy())), "paired_questions": len(both)}
        result[name] = block
    atomic_json(args.run / "answer_check.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
