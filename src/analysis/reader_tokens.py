"""Does the reader write more when its question is compressed?

Added on 31 December 2026, after all results. Uses only saved answers of the 600-question test:
input and output tokens as reported by the API (output includes reasoning), and the call time,
which is rough because the reader is a hosted model.

    python -m src.analysis.reader_tokens
"""
import json
from pathlib import Path

import pandas as pd

from src.analysis.answer_check import answers
from src.utils.artifacts import atomic_json
from src.v4.final_test import compare

RUN = Path("outputs/paper_test")


def main():
    keys = ["uid", "method", "target_ratio"]
    find = answers(RUN, "src/v3/configs/student.json")
    table = pd.read_csv(RUN / "compressed.csv", keep_default_na=False)
    table = table[table.method.isin(["original", "fixed", "v4", "llmlingua2"])]
    saved = pd.concat([pd.read_csv(p) for p in sorted(RUN.glob("shard*/responses.csv"))]).drop_duplicates(keys)
    table = table.merge(saved[[*keys, "correct"]], on=keys, validate="1:1")
    got = [find(text) for text in table.compressed_prompt]
    table["tokens_in"] = [g["usage"]["prompt_tokens"] for g in got]
    table["tokens_out"] = [g["usage"]["completion_tokens"] for g in got]
    table["seconds"] = [g["elapsed_ms"] / 1000 for g in got]
    family = table.drop_duplicates("uid").set_index("uid").base_group_id
    out = table.pivot(index="uid", columns=["method", "target_ratio"], values="tokens_out")
    right = table.pivot(index="uid", columns=["method", "target_ratio"], values="correct").astype(bool)
    full, result = ("original", 1.0), {"questions": len(out)}
    for key, part in table.groupby(["method", "target_ratio"]):
        row = {"tokens_in": float(part.tokens_in.mean()), "tokens_out": float(part.tokens_out.mean()),
               "tokens_out_median": float(part.tokens_out.median()), "seconds_median": float(part.seconds.median())}
        if key != full:
            extra, both = out[key] - out[full], right[key] & right[full]
            row["extra_out"] = compare(extra.to_numpy(), family.loc[extra.index].to_numpy())
            row["both_correct"] = {"questions": int(both.sum()), "extra_out_mean": float(extra[both].mean()),
                                   "extra_out_median": float(extra[both].median())}
        result[f"{key[0]}@{key[1]}"] = row
    atomic_json(Path("results/paper/reader_tokens.json"), result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
