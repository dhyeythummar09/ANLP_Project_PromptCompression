"""How much do API error messages that were saved as answers change the criticality labels?

    python -m src.analysis.label_errors --votes data/processed/team_v2_20261021/per_model_labels.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.artifacts import atomic_json

ERROR = "The request could not be completed. Please retry later"


def labels(votes):
    """Mean vote per span with at least two eligible readers."""
    table = votes.groupby("span_id").agg(y=("critical", "mean"), readers=("critical", "size"), category=("span_category", "first"))
    return table[table.readers >= 2]


def effect(votes):
    valid = votes[votes.vote_status == "valid"].copy()
    valid["critical"] = ~valid.is_correct_perturbed.astype(str).str.lower().isin(["true", "1", "1.0"])
    error = valid.model_answer_perturbed.astype(str).str.startswith(ERROR)
    before, after = labels(valid), labels(valid[~error])
    both = before.join(after.y.rename("clean"), how="inner")

    def by_category(table):
        return {k: round(100 * float(v), 2) for k, v in table.groupby("category").y.mean().items()}
    return {"saved_errors": int(votes.model_answer_perturbed.astype(str).str.startswith(ERROR).sum()),
            "eligible_errors": int(error.sum()), "counted_critical": int((error & valid.critical).sum()),
            "by_reader": valid[error].labeling_model.value_counts().to_dict(),
            "reliable_spans": {"before": len(before), "after": len(after)},
            "majority_labels_changed": int(((both.y > .5) != (both.clean > .5)).sum()),
            "mean_criticality": {"before": by_category(before), "after": by_category(after)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--votes", required=True)
    ap.add_argument("--record", type=Path, default=Path("results/paper/label_errors.json"))
    args = ap.parse_args()
    result = effect(pd.read_csv(args.votes, low_memory=False, keep_default_na=False))
    atomic_json(args.record, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
