"""Predict whether a *set* of deletions breaks the answer, from joint-deletion outcomes.

Single-span risks do not add up (see src/analysis/joint_deletion.py), so the
target here is the outcome of the whole deletion, not a sum of span labels.

    python -m src.v4.risk --model-dir <released v3 folder> --problems <problems.csv> \
        --responses outputs/joint_deletion_pilot/responses.csv outputs/joint_deletion_v1/responses.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.compressor.budget import words
from src.utils.artifacts import atomic_csv, atomic_json

NEGATION = re.compile(r"^(not|no|neither|nor|never|none|without|n't|\w+n't)$", re.I)
QUESTION = ["n_words", "digit_share", "keep_mean", "risk_mean"]
AMOUNT = ["removed_chars", "removed_words", "pieces"]
WORD_HEAD = ["keep_mass_lost", "keep_max", "keep_mean_deleted"]
SPAN_HEAD = ["risk_mass_lost", "risk_max", "risk_mean_deleted"]
CONTENT = ["digits_lost", "negations_lost", "last_copy_lost"]
FEATURE_SETS = {
    "amount": AMOUNT,
    "sum_of_span_risk": ["risk_sum"],
    "amount+word_head": AMOUNT + WORD_HEAD,
    "amount+span_head": AMOUNT + SPAN_HEAD,
    "all": QUESTION + AMOUNT + WORD_HEAD + SPAN_HEAD + CONTENT,
}


class Scorer:
    """Released v3 student with BOTH heads read out for every word."""

    def __init__(self, model_dir, max_length=512, stride=64):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from src.v3.model import DenseStudent
        root = Path(model_dir)
        self.torch, self.max_length, self.stride = torch, max_length, stride
        self.tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(root / "encoder_config", local_files_only=True))
        self.model = DenseStudent(encoder)
        self.model.load_state_dict(load_file(root / "model.safetensors"))
        self.model.eval()

    def __call__(self, text):
        """(keep probability, criticality probability) per whitespace word."""
        from src.v3.model import collate_questions, encode_question
        spans = [{"start": s, "end": e, "target": 0.0} for s, e, _ in words(text)]
        item = encode_question({"uid": "x", "source_dataset": "x", "original_prompt": text, "spans": spans},
                               self.tokenizer, max_length=self.max_length, stride=self.stride)
        if item["uncovered_words"]:
            raise ValueError("Tokenizer could not cover every word")
        keep, risk = np.full(len(spans), np.nan), np.full(len(spans), np.nan)
        with self.torch.inference_mode():
            for window in item["windows"]:
                batch = collate_questions([{**item, "windows": [window]}])
                a, b = self.model(*(batch[k] for k in ("input_ids", "attention_mask", "word_masks", "span_masks")))
                index = window["word_indices"]
                keep[index] = self.torch.sigmoid(a[0, :len(index)]).numpy()
                risk[index] = self.torch.sigmoid(b[0, :len(index)]).numpy()
        return keep, risk


def features(text, deleted, keep, risk):
    """``deleted`` holds character ranges; a word touched by one counts as deleted."""
    units = words(text)
    gone = np.array([any(ws < e and we > s for s, e in deleted) for ws, we, _ in units])
    bare = [re.sub(r"^\W+|\W+$", "", w).lower() for _, _, w in units]
    digit = np.array([bool(re.search(r"\d", w)) for w in bare])
    negation = np.array([bool(NEGATION.match(w)) for w in bare])
    kept_words = {w for w, g in zip(bare, gone) if not g}
    content = [w for w, g in zip(bare, gone) if g and len(w) > 2]
    edges = np.diff(np.concatenate([[0], gone.astype(int)]))
    any_gone = bool(gone.any())
    return {
        "n_words": np.log(len(units)), "digit_share": digit.mean(), "keep_mean": keep.mean(), "risk_mean": risk.mean(),
        "removed_chars": sum(e - s for s, e in deleted) / len(text), "removed_words": gone.mean(),
        "pieces": np.log1p((edges == 1).sum()),
        "keep_mass_lost": keep[gone].sum() / keep.sum(), "keep_max": keep[gone].max() if any_gone else 0.0,
        "keep_mean_deleted": keep[gone].mean() if any_gone else 0.0,
        "risk_mass_lost": risk[gone].sum() / risk.sum(), "risk_max": risk[gone].max() if any_gone else 0.0,
        "risk_mean_deleted": risk[gone].mean() if any_gone else 0.0, "risk_sum": risk[gone].sum(),
        "digits_lost": np.log1p((gone & digit).sum()), "negations_lost": np.log1p((gone & negation).sum()),
        "last_copy_lost": np.log1p(sum(w not in kept_words for w in set(content))),
    }


def build_table(response_files, problems, scorer):
    rows = pd.concat([pd.read_csv(p).assign(kind=lambda d: d["kind"] if "kind" in d else "matched_random")
                      for p in response_files], ignore_index=True)
    rows = rows[(rows.kind != "original") & ~rows.kind.str.endswith("_recheck")]
    # A random set can equal the full safe set; keep the planned all_safe row.
    rows = rows.sort_values("kind", key=lambda k: k != "all_safe", kind="stable").drop_duplicates(["uid", "spans"])
    text = problems.set_index("uid").original_prompt
    scores = {uid: scorer(text[uid]) for uid in rows.uid.unique()}
    table = pd.DataFrame([features(text[r.uid], json.loads(r.spans), *scores[r.uid]) for r in rows.itertuples()])
    for name in ("uid", "family", "source_dataset", "kind", "k", "spans"):
        table[name] = rows[name].to_numpy() if name in rows else None
    table["broke"] = (~rows.correct.astype(bool)).to_numpy().astype(int)
    return table


def classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def out_of_family(table, columns, folds=5, repeats=5):
    """Predictions for families never seen in fitting, averaged over fold draws."""
    from sklearn.model_selection import StratifiedGroupKFold
    total = np.zeros(len(table))
    for seed in range(repeats):
        for fit, held in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(table, table.broke, table.family):
            total[held] += classifier().fit(table.iloc[fit][columns], table.broke.iloc[fit]).predict_proba(
                table.iloc[held][columns])[:, 1]
    return total / repeats


def family_auc_ci(y, families, base, other=None, draws=1000, seed=42):
    """Cluster-bootstrap CI for an AUC, or for other minus base."""
    from sklearn.metrics import roc_auc_score
    index = pd.Series(range(len(y))).groupby(np.asarray(families)).apply(np.asarray).tolist()
    rng, values = np.random.default_rng(seed), []
    for _ in range(draws):
        i = np.concatenate([index[j] for j in rng.integers(0, len(index), len(index))])
        if 0 < y[i].sum() < len(i):
            values.append(roc_auc_score(y[i], base[i]) if other is None
                          else roc_auc_score(y[i], other[i]) - roc_auc_score(y[i], base[i]))
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def evaluate(table):
    from sklearn.metrics import roc_auc_score
    scores = {name: out_of_family(table, columns) for name, columns in FEATURE_SETS.items()}
    masks = {"all_sets": np.ones(len(table), bool), **{k: (table.kind == k).to_numpy() for k in ("all_safe", "matched_random")}}
    report = {"sets": len(table), "broke": int(table.broke.sum()), "families": int(table.family.nunique())}
    for part, mask in masks.items():
        y = table.broke.to_numpy()[mask]
        if not 0 < y.sum() < len(y):
            continue
        fam, base = table.family.to_numpy()[mask], scores["amount"][mask]
        report[part] = {"sets": int(mask.sum()), "broke": int(y.sum()), "auc": {
            name: {"auc": float(roc_auc_score(y, s[mask])), "ci95": family_auc_ci(y, fam, s[mask], draws=300),
                   "gain_over_amount_ci95": None if name == "amount" else family_auc_ci(y, fam, base, s[mask], draws=300)}
            for name, s in scores.items()}}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--responses", nargs="+", required=True)
    ap.add_argument("--output-dir", default="outputs/v4_risk")
    args = ap.parse_args()
    table = build_table(args.responses, pd.read_csv(args.problems, keep_default_na=False), Scorer(args.model_dir))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(table, out / "table.csv")
    report = evaluate(table)
    atomic_json(out / "report.json", report)
    for part, block in ((k, v) for k, v in report.items() if isinstance(v, dict)):
        print(f"{part}: {block['broke']}/{block['sets']} broke")
        for name, r in block["auc"].items():
            gain = r["gain_over_amount_ci95"]
            print(f"  {name:18s} AUC {r['auc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
                  + (f"  vs amount [{gain[0]:+.3f}, {gain[1]:+.3f}]" if gain else ""))


if __name__ == "__main__":
    main()
