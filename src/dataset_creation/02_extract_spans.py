"""
STEP 2: For each problem, find candidate spans in our target categories,
plus length-matched random control spans. Pure rule-based tagging with
spaCy -- no model API calls yet, so this step is fast and free to re-run.

The extraction rules live in src/spans/extract.py. Random controls never overlap
a curated span and are seeded from the question text, so re-runs are deterministic.

Each span also gets a `span_granularity` ("token" / "phrase" / "clause"),
so later analysis can ask whether longer critical spans are harder for
existing compressors to preserve than single critical tokens.

First time only:
    pip install spacy && python -m spacy download en_core_web_sm

Run: python src/dataset_creation/02_extract_spans.py
Output: data/candidate_spans.csv
"""

import os
import sys

import pandas as pd
import spacy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import config
# Same extractor as training and deployment, so span definitions cannot drift.
from src.spans.extract import find_spans


def main():
    nlp = spacy.load("en_core_web_sm")
    df = pd.read_csv(config.RAW_PROBLEMS_FILE).fillna("")
    rows = []

    for _, row in df.iterrows():
        inserted = row.get("inserted_context", "") or ""
        spans = find_spans(row["original_prompt"], inserted_context=inserted, nlp=nlp)

        for span_text, start, end, category, granularity in spans:
            # Neutral placeholder instead of straight deletion ==> deleting a span outright can leave grammatically broken text, and then a
            # wrong answer might just be the model getting confused by bad grammar rather than actually losing critical information.
            perturbed = row["original_prompt"][:start] + "[MASKED]" + row["original_prompt"][end:]
            rows.append({
                "example_id": row["example_id"],
                "source_dataset": row["source_dataset"],
                "original_prompt": row["original_prompt"],
                "ground_truth_answer": row["ground_truth_answer"],
                "span_text": span_text,
                "span_category": category,
                "span_granularity": granularity,
                "span_start": start,
                "span_end": end,
                "perturbed_prompt": perturbed,
            })

    out = pd.DataFrame(rows)
    out.to_csv(config.SPANS_FILE, index=False)
    print(f"Saved {len(out)} candidate spans across {out['example_id'].nunique()} problems")
    print("\nBy category:")
    print(out["span_category"].value_counts())
    print("\nBy granularity:")
    print(out["span_granularity"].value_counts())


if __name__ == "__main__":
    main()
