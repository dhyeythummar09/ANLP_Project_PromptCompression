# Symbiote Paper — Branch Audit, Current Holes & Jan 4 Sprint Plan

**Date:** December 29, 2026  
**Target:** Paper review & submission window by **January 4, 2027** (6 days)

---

## 1. Status of `origin/paper` (`5b096fa`)

- **What was done:** Teammate consolidated `final_eval/` into `src/` as the single canonical codebase, removed duplicate V1 files and one-off repair scripts, unified span extraction into `src/spans/extract.py`, and updated `README.md`, `RESULTS.md`, `docs/CODE_MAP.csv`, and notebooks `02`–`05` to import from `src/`.
- **What was NOT done yet:** No new experiments (multi-span interaction, improved V3 fusion, or dynamic compression budgets) have been implemented or run on `paper` yet.
- **Note for local work:** Local `main` is at `1a6a95b`; switch to a local `paper` branch tracking `origin/paper` before editing `src/v3/`.

---

## 2. The 4 Submission Holes (Audited Against `results/v3/20261030/claims.csv`)

If we tried to submit the current repo as a paper today, reviewers would reject on four concrete gaps:

1. **Hole 1 — Criticality Supervision Doesn’t Statistically Beat Teacher-Only:**
   Primary contrast `CF - TO` at `r=0.50` is `+4.69 pp` with 95% CI `[-4.69, +15.63]`, and `span_head` is discarded at inference. Reviewers will ask why counterfactual labels are needed if `Teacher-Only` performs within noise.
2. **Hole 2 — Diagnosed Objective Mismatch Without a Tested Fix:**
   V2 kept `79.5%` of critical spans yet trailed LLMLingua-2 by ~23 pp because single-span masking misses simultaneous multi-deletion interactions, **and** `V3` still loses on `bbh_object_counting` (`33.3%` at `0.50`).
3. **Hole 3 — Fixed Budgets (`0.50 / 0.75`) + Underpowered `64`-Family Test:**
   Same fixed ratio is forced on `bbh_object_counting` (collapses `−61.1 pp`) and `bbh_formal_fallacies` (`−22.2 pp`). Test set has only `64` families (`1` seed, `2` navigation, `6` GSM8K).
4. **Hole 4 — No Conference/Workshop Manuscript Yet:**
   Current write-ups (`symbiote_standalone.tex`, `README.md`) are course-report artifacts, not a structured ACL/EMNLP-format paper with related work, unified ablations, and Pareto figures.

---

## 3. Focused 6-Day Execution Plan (Dec 29 → Jan 4)

With 6 days left, avoid launching a large new $O(N^2)$ API labeling campaign. Prioritize **high-ROI, fast-turnaround experiments** that directly close Holes 1–3:

### Phase 1: Dec 29–30 — Branch Sync + Zero-API-Cost V3 & Dynamic Baseline
- **Setup:** Checkout `origin/paper` (`src/`) and verify `pytest` passes on `src/tests/` and `src/v3/tests/`.
- **Offline Dynamic Budget Baseline (Zero training/API cost):** Using `dev` and `test` rows in `results/v3/20261030/per_question.csv`, test a lightweight **Dynamic Ratio Router** (predicting `0.50 / 0.75 / 1.00` from `[CLS]` / task + prompt length + `span_head` criticality density) to verify Accuracy vs. Token-Retention Pareto gains over static `0.50 / 0.75`.
- **Dual-Head Inference Fusion (`keep_head` + `span_head`) + `number+entity` Atomic Protection:** Test directly on existing `teacher_cf/best.pt` to measure how much retaining `span_head` at inference rescues `bbh_object_counting` and `gsm_ic`.

### Phase 2: Dec 31 – Jan 1 — Retrain Improved V3 + Multi-Seed + Iterative Pruning
- **Retrain V3 (`src/v3/train.py`, ~80s/run on T4 GPU)** with:
  1. **Criticality-weighted distillation** (`(1 + β·crit(w)) · BCE_word`) +
  2. **Outcome-filtered ("verified") teacher targets** (drop broken `r=0.50` teacher compressions).
  3. **3 random seeds** comparing `Teacher-Only` vs. `Improved V3` to tighten the paired confidence interval.
- **2-to-3 Step Iterative Pruning:** Re-run the 11 ms encoder between small deletion steps (`100% → 75% → 50%`) as a zero-API-cost multi-span interaction fix.
- **Dynamic Risk-Budgeted Cutoff:** Stop deleting once cumulative deleted `span_head` criticality hits risk threshold $\epsilon$ (clamped in `[0.45, 0.90]`), plus a small **sparse dependency-pair diagnostic** (`nummod+entity`) if spare API quota permits.

### Phase 3: Jan 2 — Final Frozen Evaluation & Figures
- Run downstream reader evaluation (Qwen + Nemotron/GPT-OSS) on **Improved V3 (Dual-Head + Weighted/Filtered)**, **Iterative Pruning**, and **Dynamic Risk-Budgeted** vs. **Static `0.50 / 0.75`**, **V3 TO**, and **LLMLingua-2**.
- Generate publication-ready **Accuracy vs. Actual Retention Pareto curves** and per-task breakdown tables.

### Phase 4: Jan 3–4 — Paper Writing & Submission Audit
- **Jan 3:** Draft the full LaTeX paper (4-page workshop or 8-page main track) framed around the complete arc:
  1. Counterfactual dataset & 0.907 AUC scorer $\rightarrow$
  2. Exposing the Critical-Span Paradox / Objective Mismatch $\rightarrow$
  3. Closing the gap with Risk-Weighted Dual-Head V3 + Iterative Pruning + Dynamic Budget Allocation (**9.7× faster** than LLMLingua-2).
- **Jan 4:** Audit every table/CI against CSVs, polish figures/related work, and submit.

---

## 4. Suggested Team Split for Dec 29 – Jan 4

- **Person 1 (V3 Modeling & Retraining):** Criticality-weighted + outcome-filtered distillation in `src/v3/train.py`, 3-seed runs, Dual-Head inference fusion.
- **Person 2 (Dynamic Budget & Iterative Pruning):** Offline Pareto test on `per_question.csv`, risk-budgeted cutoff + MLP ratio router, 3-step iterative pruning in `src/v3/compression.py`.
- **Person 3 (Eval & Diagnostics):** Reader eval runs across Qwen/Nemotron, paired bootstrap CIs, sparse `nummod+entity` pair-risk assay.
- **Person 4 (Paper Lead):** ACL/EMNLP LaTeX template, Related Work, figures/tables, and claim-to-CSV verification.

