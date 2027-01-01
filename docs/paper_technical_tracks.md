# Symbiote Paper — Consolidated Technical Tracks (Deep Dive)

**Context:** On the audited 64-family V3 test cohort (`results/v3/20261030/per_question.csv` & `per_task.csv`, Qwen reader), V3 CF scored **42.19% (27/64)** at `r=0.50` vs. LLMLingua-2’s **48.44% (31/64)**, and **85.94% (55/64)** at `r=0.75` vs. LLMLingua-2’s **82.81% (53/64)**. Paired `CF - TO` at `r=0.50` was `+4.69 pp` (95% CI `[-4.69, +15.63]`).

---

## Diagnostic Root Causes (From Audited Code & Test Results)

1. **Task-Concentrated Failure at `r=0.50`:**
   Almost the entire gap to LLMLingua-2 at `r=0.50` comes from **`bbh_object_counting`** (`CF wins = 1`, `L2 wins = 6`; V3 CF drops from **94.4%** at `0.75` to **33.3%** at `0.50`) and **`gsm_ic`** (`CF wins = 4`, `L2 wins = 5`). Meanwhile, on **`bbh_formal_fallacies`**, V3 CF already beats both LLMLingua-2 (**77.8% vs. 66.7%**) and Teacher-Only (**55.6%**).
2. **`span_head` Is Discarded at Inference:**
   In `src/v3/compression.py` (`infer_text` / `predict_words`), only `keep_head` is used at test time. The `0.2 * L_span` auxiliary loss only nudges the shared encoder during backprop.
3. **Noisy Teacher Distillation + Missing `number+entity` Grouping:**
   `src/v3/train.py` trains `keep_head` on LLMLingua-2's `r=0.50` labels even on the ~35–40% of prompts where LLMLingua-2 itself caused the reader to fail. Furthermore, `atomic_ranges()` protects individual numbers and negations, not coupled `number + entity` pairs (e.g., `"two apples"`).
4. **Fixed Ratios Ignore Extreme Task Fragility Differences:**

| Task | `n` | Orig (`1.00`) | V3 CF (`0.75`) | V3 CF (`0.50`) | Drop (`0.75 → 0.50`) |
|---|---:|---:|---:|---:|---|
| `bbh_date_understanding` | 11 | 81.8% | 72.7% | **18.2%** | **−54.5 pp** |
| `bbh_object_counting` | 18 | 100.0% | 94.4% | **33.3%** | **−61.1 pp** |
| `gsm_ic` | 18 | 100.0% | 94.4% | 50.0% | −44.4 pp |
| `bbh_formal_fallacies` | 9 | 100.0% | 100.0% | **77.8%** | **−22.2 pp** |

---

## Track 1: Tractable Multi-Span Interaction (Fixing the Objective Mismatch)

Full $2^N$ subset search is exponential and $\binom{N}{2}$ all-pairs labeling is expensive (~2,400+ calls). Three practical alternatives:

### 1A. Dependency-Guided Sparse Pair-Risk Graph ($O(N)$ Pairs)
- **Idea:** Only create candidate pair edges $(s_i, s_j)$ when spans are **syntactically/semantically linked** in spaCy (`nummod + entity`, shared coreferent entity, or same conditional clause) **and** both have low single-span criticality (`y < 0.5`).
- **Model:** Reuse the `[h_A || h_B || h_A - h_B || h_A * h_B]` `PairRiskScorer` representation (or 1-layer GAT over the sparse graph).
- **Inference:** Veto dropping both $A$ and $B$ together when pair risk is high, or merge coupled pairs into `atomic_ranges()`.
- **Cost:** ~2–3 pairs per prompt instead of $\binom{N}{2}$.

### 1B. Iterative / Sequential Conditional Pruning *(Zero New Labels)*
- **Idea:** Instead of ranking once on the intact prompt and deleting 50% in one shot, run **3 mini-pruning steps** (`100% → 80% → 65% → 50%`), re-running the 11 ms DistilBERT encoder on the surviving text at each step.
- **Why it helps:** Remaining span scores update conditioned on what was already deleted (if `"1648"` is dropped in Step 1, `"Thirty Years' War"` gets boosted in Step 2). Latency stays ~35–45 ms (>2× faster than LLMLingua-2).

### 1C. Hierarchical Sentence-First Gating (Targets `GSM-IC`)
- Score sentences first (mean criticality + entity/number overlap with the question sentence), dropping irrelevant distractor sentences *before* word-level pruning inside reasoning sentences.

---

## Track 2: Better Ways to Combine Teacher Supervision & Counterfactual Criticality (Fixing V3)

All four options require **zero new reader API calls** to train (they reuse the 896 training prompts + existing LLMLingua-2 teacher outputs; ~80s per Kaggle T4 run):

1. **2A. Dual-Head Inference Fusion + Criticality Floor *(Testable on existing `teacher_cf/best.pt`)*:**
   Keep **both** `keep_head` and `span_head` active at test time:
   $$\text{score}(w) = (1 - \alpha)\,p_{\text{word}}(w) + \alpha\,\text{crit}_{\text{span}}(w)$$
   plus pinning high-risk spans (`crit_span > τ`) or `number + entity` pairs. Preserves syntax via `keep_head` while `span_head` vetoes fatal operand/entity deletions.
2. **2B. Criticality-Weighted Distillation Loss:**
   Weight per-word teacher BCE by `(1 + β · crit(w))` so mistakes on counterfactually risky tokens are penalized far more heavily than filler words.
3. **2C. Outcome-Filtered ("Verified") Teacher Distillation:**
   Train `keep_head` **only** on LLMLingua-2 compressions where the reader still answered **correctly** (or fall back to `r=0.75` teacher labels where `r=0.50` broke the prompt), avoiding imitation of broken compressions.
4. **2D. Cross-Head Ranking Consistency Loss:**
   If span $A$ has higher counterfactual criticality than span $B$ (`y_A > y_B + 0.3`), penalize `keep_head` whenever it ranks $B$ above $A$.

---

## Track 3: Feature-Driven Dynamic Compression Budget (Prof. Manish’s Suggestion)

Fixes the blind uniform `0.50 / 0.75` budget across tasks of wildly different fragility:

### 3A. Risk-Budgeted Cutoff *(Zero Extra Training — Uses `span_head`)*
Delete lowest-priority words **only until cumulative deleted `span_head` criticality reaches a risk ceiling $\epsilon$** (clamped to `r ∈ [0.40, 0.90]`):
$$\sum_{s \in \text{deleted}} \hat{y}_{\text{span}}(s) \le \epsilon$$
- Dense `bbh_object_counting` stops early (~80–85% kept) instead of collapsing.
- Redundant `gsm_ic` / `formal_fallacies` compresses aggressively (~45–55% kept).

### 3B. Learned Dynamic Ratio Router *(Testable Offline Immediately)*
- **Inputs:** DistilBERT `[CLS]` + prompt length + task-type/syntax features + **mean & p90 `span_head` criticality density**.
- **Output:** Predicted safe retention ratio $\hat{r} \in \{0.50, 0.75, 1.00\}$ (or continuous `[0.45, 0.95]`).
- **Offline validation:** `results/v3/20261030/per_question.csv` already contains `dev` (`480` rows) and `test` (`704` rows) outcomes at `0.50`, `0.75`, and `1.00`—so we can evaluate the **Accuracy vs. Mean Retention Pareto curve** offline before spending any API budget.

