"""Which deleted spans have to come back? Exploratory, added after the group-check results.

Compares the spans the group check restored with the other safe spans of the same broken prompts.

    python -m src.analysis.repair_kinds
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.group_check import as_spans, fixes
from src.analysis.paper_figures import PROBLEMS, RUNS
from src.utils.artifacts import atomic_json
from src.utils.statistics import cluster_ci

NUMBER = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|half|third|quarter|eighth|twice|double|triple|first|second)\b", re.I)
NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|none|without|n't)\b", re.I)


def kind(text, start, question):
    """One coarse kind per span, checked in this order."""
    options = question.find("Options:")
    if 0 <= options < start:
        return "answer option"
    if NEGATION.search(text):
        return "negation"
    if NUMBER.search(text):
        return "number"
    # A capital that only ever opens a sentence or line ("Turn", "How") is not evidence of a name.
    inside = {m.group() for m in re.finditer(r"\b[A-Z][a-z]+", question)
              if not re.search(r"(?:^|[.!?:][\"']?\s+|\n)[\"'-]*\s*$", question[:m.start()])}
    return "name" if any(w in inside for w in re.findall(r"\b[A-Z][a-z]+", text)) else "other"


def main():
    questions = pd.read_csv(PROBLEMS, keep_default_na=False).set_index("uid").original_prompt
    rows = []
    for name in ("DeepSeek", "Gemma"):
        for uid, row in fixes(RUNS[name]).iterrows():
            back = set(as_spans(row.back))
            for start, end in as_spans(row.spans):
                rows.append({"reader": name, "uid": uid, "family": row.family, "restored": (start, end) in back,
                             "text": questions[uid][start:end], "kind": kind(questions[uid][start:end], start, questions[uid])})
    table = pd.DataFrame(rows)
    result = {"prompts": int(table.groupby(["reader", "uid"]).ngroups), "restored": int(table.restored.sum()), "other": int((~table.restored).sum()), "kinds": {}}
    for name in ("answer option", "negation", "number", "name", "other"):
        is_kind = (table.kind == name).to_numpy(float)
        got, rest = table.restored.to_numpy(), table[table.kind == name]
        result["kinds"][name] = {"share_of_restored": float(is_kind[got].mean()), "share_of_other": float(is_kind[~got].mean()),
                                 "spans": len(rest), "restored_rate": float(rest.restored.mean()),
                                 "restored_rate_ci95": list(cluster_ci(rest.restored.to_numpy(float), rest.family.to_numpy()))}
    atomic_json(Path("results/paper/readers/repair_kinds.json"), result)
    print(json.dumps(result, indent=1))
    for name, part in table[table.restored].groupby("kind"):
        print(name, sorted(part.text.str.strip().tolist()))


if __name__ == "__main__":
    main()
