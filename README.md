# Symbiote: Counterfactual Span Criticality for Reasoning-Prompt Compression

**Team Symbiote, International Institute of Information Technology, Hyderabad (Advanced NLP course project)**
Pranav Srivastava · Vikhyath Pattipaty · Chatrathi Abhinav · Dhyey Thummar

[**Final model on Hugging Face**](https://huggingface.co/Pranav-Sriv/symbiote-v3-prompt-compressor) ·
[Final report](reports/Report_Final.pdf) · [Mid-evaluation report](reports/Report_Mid.pdf) ·
[Detailed results](RESULTS.md) · [Code index](docs/CODE_MAP.csv)

---

## Contents

1. [TL;DR](#1-tldr)
2. [Motivation](#2-motivation)
3. [Research questions](#3-research-questions)
4. [Contributions](#4-contributions)
5. [Pipeline overview](#5-pipeline-overview)
6. [Dataset creation](#6-dataset-creation)
7. [What the labels show (before any training)](#7-what-the-labels-show-before-any-training)
8. [Models and compression methods](#8-models-and-compression-methods)
9. [Experimental setup](#9-experimental-setup)
10. [Results](#10-results)
11. [Comparison with LLMLingua-2 and other baselines](#11-comparison-with-llmlingua-2-and-other-baselines)
12. [Ablations and follow-up experiments](#12-ablations-and-follow-up-experiments)
13. [Mid-evaluation results and how our conclusions changed](#13-mid-evaluation-results-and-how-our-conclusions-changed)
14. [Answers to the research questions](#14-answers-to-the-research-questions)
15. [Key takeaways](#15-key-takeaways)
16. [Limitations and future work](#16-limitations-and-future-work)
17. [Compute and cost](#17-compute-and-cost)
18. [Released models](#18-released-models)
19. [Repository layout](#19-repository-layout)
20. [Using the model and reproducing results](#20-using-the-model-and-reproducing-results)
21. [Tech stack](#21-tech-stack)

---

## 1. TL;DR

**Prompt compression** shortens the input to a large language model (LLM) to save
cost and time. Reasoning questions make this risky: deleting one number or one
"not" can change the answer.

**Main question:** *Can counterfactual, span-level sensitivity ("does the LLM
still answer correctly if we remove this piece?") be learned and used to compress
reasoning prompts better, and where does it fail?*

What we did:

1. **Built a counterfactual dataset.** We masked candidate spans of 1,000 reasoning
   questions one at a time and asked three LLMs (GPT-OSS-120B, Qwen3.7-Max,
   GLM-5.3-Flash) to answer again. This gave **13,966 reliable soft
   "criticality" labels**.
2. **Analysed the labels.** Numbers (46.7%) and negations (26.9%) are the most
   critical span types; random spans are 17.4%. It depends strongly on the task.
   The three LLMs agree 82-85% of the time.
3. **Trained a DistilBERT span scorer** that predicts the labels well
   (**ROC-AUC 0.907**, vs 0.822 for a feature model and 0.752 for a category prior).
4. **Built three generations of compressors** (v1 hybrid → corrected v2 →
   v3 dense student) and compared them with **LLMLingua-2, LLMLingua, Selective
   Context and random deletion** using real downstream LLM answers from **three
   reader LLMs**.
5. **Final model (v3):** a 66M-parameter DistilBERT compressor that runs in
   **~11 ms per question** with no LLM calls. At a 75% token budget it keeps
   **85.9% accuracy** (full questions: 92.2%).

**Honest conclusion:** span criticality is **measurable and learnable**, but its
**added benefit for compression is not established**. Our compressor kept *more*
critical spans than LLMLingua-2 yet answered *fewer* questions correctly.
Knowing that removing *one* span hurts does not tell you which *combination* of
spans can be removed together.

---

## 2. Motivation

- Existing compressors decide what to delete with a **proxy signal**: perplexity or
  self-information from a small language model (LLMLingua, Selective Context), or
  a classifier trained to imitate GPT-4 compressions (LLMLingua-2).
- They implicitly assume that what a small surrogate model finds "unsurprising" is
  also what the target LLM doesn't need. For reasoning questions this can fail:
  a predictable number can still be essential to the answer.
- **Our idea:** instead of guessing importance, **measure it directly**. Remove a
  span, ask the LLM again, and see whether the answer breaks. Repeat across
  several LLMs to get a less model-specific signal, then train a small model to
  predict it.

---

## 3. Research questions

Final report:

| RQ | Question |
| --- | --- |
| **RQ1: Measurement** | Which kinds of candidate spans (numbers, negations, entities, ...) are operationally critical, and does this vary by task? |
| **RQ2: Consistency** | How consistent are criticality judgements across different reader LLMs? |
| **RQ3: Utility** | Does predicting and preserving these critical spans improve downstream compression accuracy? |

The mid-evaluation also asked about **transfer**: does a compressor trained on
labels from some LLMs still work for an unseen LLM? This was tested with
DeepSeek-V4-Flash at mid-eval and **Nemotron** in the final evaluation.

---

## 4. Contributions

1. **A multi-reader counterfactual annotation framework** that produces soft
   span-criticality targets from three LLMs, with eligibility filtering and
   strict regrading.
2. **An empirical characterisation** of which span categories are critical in
   which reasoning tasks, including cross-model agreement and sensitivity analyses.
3. **A learned span scorer** that predicts these labels well above simple baselines.
4. **An end-to-end evaluation of criticality-guided compression** against four
   external baselines on three readers. It includes a **matched ablation**: two
   identical students trained with and without criticality loss.
5. **Released artifacts:** the final model on Hugging Face, inference code, and
   saved evidence so published scores can be replayed without API calls.

---

## 5. Pipeline overview

```text
 1,000 questions (GSM8K, GSM-IC, BIG-Bench Hard)
        │
        ▼
 Span extraction (spaCy): number, entity, negation, comparison,
 action verb, distractor sentence, random control
        │
        ▼
 Counterfactual labeling: mask one span → ask 3 LLMs → did the answer break?
        │
        ▼
 Consensus: soft label = fraction of eligible LLMs that failed  (13,966 spans)
        │
        ├──► Analysis: which spans/tasks are critical? Do LLMs agree?   (RQ1, RQ2)
        │
        ▼
 Train DistilBERT span scorer (family-held-out 5-fold, AUC 0.907)
        │
        ▼
 Compressors: v1/v2 hybrid (scorer + surprisal + rules)
              v3 dense student (LLMLingua-2 imitation + criticality loss)
        │
        ▼
 Downstream evaluation: compress question to ≤50% / ≤75% of tokens
 → reader LLM answers → accuracy vs LLMLingua-2 etc.                (RQ3)
```

---

## 6. Dataset creation

Code: [src/dataset_creation/](src/dataset_creation/) (`01_load_data.py` →
`02_extract_spans.py` → `03_counterfactual_labeling.py` → `04_build_consensus.py`),
settings in [config.py](config.py). The label recovery and corrections from v2
onwards are in [final_eval/preparation/](final_eval/preparation/).

### 6.1 Source questions

| Benchmark | Questions | What it tests | Why we chose it |
| --- | ---: | --- | --- |
| **GSM8K** (test split) | 200 | Multi-step grade-school math | Critical information sits in a few numbers and entities |
| **GSM-IC** | 200 | GSM8K + one inserted **irrelevant sentence** | Can a compressor drop distractors? |
| **BIG-Bench Hard**: date understanding, formal fallacies, logical deduction (3 objects), navigation, object counting, shuffled-object tracking (3 objects) | 6 × 100 = 600 | Logical / symbolic reasoning | Small connectives ("unless", "not") decide the answer |
| **Total** | **1,000** | | |

**Question families.** A GSM8K question and its GSM-IC distractor version are
near-duplicates, so they are grouped into a **family** (1,000 questions = **848
families**). Every train / validation / test split keeps whole families together,
so the model is never tested on a sibling of a training question.

### 6.2 Span extraction

Candidate spans are extracted with **spaCy** (`en_core_web_sm`) and stored as
character offsets. Multi-word phrases ("at least", "more than") use spaCy's
`PhraseMatcher`, and overlapping matches are resolved to the longest span.

| Category | How it is extracted | Examples | Hypothesis |
| --- | --- | --- | --- |
| **Number / quantity** | Numeric tokens, extended with an attached unit noun | "4", "30 pens", "$25" | Operands of the arithmetic |
| **Named entity** | spaCy NER (PERSON, ORG, GPE, PRODUCT) | "Janet", "the bakery" | Who/what the problem is about |
| **Negation** | Phrase list | "not", "never", "n't", "without", "no longer" | Flips the logic |
| **Comparison / conditional** | Phrase list | "if", "unless", "more than", "at least", "before" | Defines relations and conditions |
| **Action verb** | Main clausal verbs (auxiliaries excluded) | "gives", "sold", "bought" | Encodes the operation |
| **Distractor context** | The sentence GSM-IC inserted (found by diffing with GSM8K) | "The weather was sunny that morning." | Should be safe to delete |
| **Random control** | Random 1-3 token window | any | Baseline: are curated categories more critical than random text? |

Each span also gets a **granularity** tag: token (1 token), phrase (2-4) or
clause (5+). About 15,400 candidate spans were extracted at mid-evaluation.

### 6.3 The labellers

Three LLMs, chosen to come from different model families and providers, were
used as **labellers**:

| Labeller (API identifier) | Provider | Described at mid-eval as |
| --- | --- | --- |
| `openai/gpt-oss-120b` | Groq | Sparse MoE, 120B total parameters (OpenAI open-weight) |
| `qwen3.7-max` | MotAPIs | Dense, ~27B (Alibaba) |
| `glm-5.3-flash` | MotAPIs | Sparse MoE, ~40B (Zhipu AI) |

All labellers use the same prompt, which forces a parseable answer line:

```text
Solve this problem. You may reason briefly, but you MUST end your response with a
line in exactly this format:
Final Answer: <your answer>

Problem: {question}
```

The labelling script includes a response cache, per-provider rate limiting,
daily call caps and checkpointing, so the work could be split across team members'
machines (`WORKER_ID`) and merged afterwards.

### 6.4 Counterfactual labeling procedure

For every (question, span, labeller) triple:

1. **Original call:** ask the labeller the full question. If its answer is
   **wrong**, it is **not eligible** for that question. Its later failures can't be
   blamed on the masked span.
2. **Perturbed call:** replace the span with `[MASKED]` and ask again.
3. **Vote:** if the perturbed answer is now wrong, this labeller votes the span
   **critical** (1); otherwise **not critical** (0).

```text
Original : "Janet has 3 apples. She buys 10 more. How many does she have?"   → 13 ✓
Mask "3" : "Janet has [MASKED] apples. She buys 10 more. How many ..."       → ✗  critical
Mask verb: "Janet has 3 apples. She [MASKED] 10 more. How many ..."          → 13 ✓ not critical
```
*(Illustrative example.)*

**Formal definition.** For question *x* with gold answer *a*, span *s*, and the
set *E* of eligible labellers:

```text
c_m(x, s) = 1 − correct( m(x with s masked), a )        # 1 if model m now fails
y(x, s)   = Σ_{m ∈ E} c_m(x, s) / |E|                     # soft criticality in [0, 1]
```

- **Soft label** *y*: fraction of eligible labellers that failed (e.g. 2 of 3 → 0.67).
  This is what the scorer learns.
- **Binary label:** strict majority, *y* > 0.5. A 1-1 tie between two labellers
  stays a soft 0.5 and is not counted as critical.
- **Reliability filter:** a span is kept only if **at least 2 labellers** were eligible.

**Grading.** Answers are checked against the **benchmark gold answer** using
task-specific normalisers (numeric, multiple-choice letter, yes/no, ...), not by
string equality. Empty, unparseable or "insufficient information" answers count as
failures (an *operational* failure), and their parse status is stored separately.

### 6.5 Final dataset

| Statistic | Value |
| --- | ---: |
| Deduplicated model/span votes | 38,603 |
| Eligible votes (labeller got the original right) | 37,979 |
| Excluded original-answer failures | 624 |
| Perturbed outcomes changed by strict regrading (v2 fix) | 1,125 |
| **Reliable span labels (≥2 eligible labellers)** | **13,966** |
| Questions / families covered | 912 / 778 |
| Spans with 2 / 3 eligible labellers | 4,179 / 9,787 |
| Spans with 0 critical votes / unanimous / mixed | 9,342 / 1,628 / 2,996 |

Each row stores the question id, source dataset, span text, character start/end,
category, granularity, labelling model, original answer, perturbed answer and
whether it changed. The consensus file has one row per span with its soft score.

> **v2 label correction.** For the final report we recovered the team's labelling
> export, removed duplicates, **excluded 624 ineligible votes**, **regraded 1,125
> outcomes** with stricter answer matching, and rebuilt the consensus. All results
> from v2 onwards use these corrected labels.

---

## 7. What the labels show (before any training)

### 7.1 Criticality by span category (RQ1)

| Category | Reliable spans | Mean soft criticality | Strict-majority critical |
| --- | ---: | ---: | ---: |
| **Number** | 3,137 | **46.72%** | 42.84% |
| **Negation** | 358 | **26.86%** | 22.35% |
| Distractor context | 177 | 22.13% | 18.08% |
| Entity | 3,283 | 20.36% | 16.69% |
| *Random control* | 2,726 | *17.35%* | *13.72%* |
| Comparison / conditional | 411 | 7.70% | 3.65% |
| Action verb | 3,874 | 6.28% | 2.71% |

- **Numbers and negations** are clearly more critical than random text.
- **Comparisons and verbs** are *less* critical than random spans when masked alone,
  so not every "linguistically important" category matters.
- Most spans are not critical at all (9,342 of 13,966 have zero critical votes).
  This is why compression is possible.

### 7.2 Criticality by task × category (mean soft criticality, %)

| Task | Number | Negation | Entity | Compare | Verb | Distractor | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | **69.5** | 5.6* | 7.3 | 11.8 | 4.8 | — | 18.1 |
| GSM-IC | **63.9** | 20.6 | 9.3 | 9.2 | 6.0 | 22.1 | 21.3 |
| Date understanding | 23.3 | 0.0* | 6.3 | 8.3* | 4.2 | — | 11.5 |
| Formal fallacies | 5.2 | **38.4** | 28.6 | 33.3* | 2.9 | — | 16.0 |
| Logical deduction | 19.2 | — | 12.3 | 0.0 | 2.2 | — | 7.9 |
| Navigation | 35.5 | 5.2 | — | 2.7 | 16.5 | — | 19.5 |
| Object counting | **98.9** | — | — | — | 8.2 | — | 38.2 |
| Object tracking | 13.9 | — | 28.2 | — | 0.7 | — | 6.8 |

\* fewer than 10 spans; — no reliable spans.

**What matters depends on the task:** numbers are vital in math (69%) and counting
(99%) but nearly irrelevant in formal fallacies (5%), where negation (38%) and
entities (29%) matter instead. A single fixed "keep numbers" rule cannot work
for every task.

### 7.3 Do the LLMs agree? (RQ2)

| Labeller pair | Common spans | Overall agreement | Agreement on critical | Agreement on non-critical | Cohen's κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLM / GPT-OSS | 10,765 | 82.15% | 59.81% | 88.52% | 0.487 |
| GLM / Qwen | 9,907 | 84.48% | 68.02% | 89.75% | 0.578 |
| GPT-OSS / Qwen | 12,868 | 85.00% | 62.23% | 90.64% | 0.530 |

The LLMs agree well overall, but mostly on what is **not** critical. On critical
spans, agreement falls to 60-68%. Criticality is partly **model-specific**, which
is why we use soft consensus labels instead of treating any one model as ground truth.

![Cross-labeller agreement](results/figures/label_agreement.png)

### 7.4 Sensitivity check: unparseable answers

Of 8,271 critical votes, **4,385 (53%)** came from answers that were unparseable,
truncated or "not enough information", not a clear wrong number. As a check, we
recomputed labels **without** these answers (12,296 spans remain, 275 majority
labels change). Numbers are still more critical than random spans (27.4% vs 9.9%).
The models were trained on the original labels, which measure "did the LLM still
deliver a correct answer?", not proven semantic necessity.

---

## 8. Models and compression methods

### 8.1 Summary of model versions

| Version | What is trained | How it compresses | Role |
| --- | --- | --- | --- |
| **v1 (mid-eval)** | DistilBERT span scorer | Hybrid: scorer + surprisal + rules | Original method |
| **v2 (corrected)** | Same scorer, retrained on corrected labels, 5 family-disjoint folds, unweighted BCE | Same hybrid + grouped variant + cheap reference | Corrected reproduction |
| **v3 teacher-only (TO)** | Dense DistilBERT student imitating LLMLingua-2 | Keep top-scoring words up to an exact token budget | Control |
| **v3 + criticality (CF)** | Same student + span-criticality loss | Same selector | **Final model** |

### 8.2 Span scorer (v1 / v2)

- Encodes the **whole question** with `distilbert-base-uncased`, **mean-pools** the
  subword vectors covering each span, and predicts a sigmoid criticality score.
- Trained on the soft labels with binary cross-entropy.
- **Family-disjoint 5-fold cross-validation:** every evaluated question is scored by
  a fold that never saw its family.
- Baselines for label prediction: a **ridge regression** on hand features (task,
  category, relative position/length, log lengths, has-digit) and a
  **category prior** (mean label of the category in the training fold).

### 8.3 Hybrid compressor (v1 / v2)

Each word *j* gets a priority:

```text
p_j = 0.5 × (learned criticality ĉ_j) + 0.5 × (DistilGPT2 surprisal rank I_j) + (structural bonus B_j)
```

- **Structural bonus:** +0.4 for number spans, digit-bearing words and number-modified
  nouns; +0.2 for words in the question sentence (combined by maximum, not summed).
- Lowest-priority words are deleted until the text fits the token budget.

Configurations of the same pipeline:

| Configuration | Uses |
| --- | --- |
| **Hybrid** (`ours`) | criticality + surprisal + bonuses |
| **Scorer-only** | criticality + bonuses |
| **Signal-only** | surprisal + bonuses (no trained model) |
| **Grouped hybrid** (v2) | Hybrid, but deletes whole units so spans aren't cut in half |
| **Cheap grouped reference** (v2) | Category priors instead of the neural scorer |

### 8.4 v3 dense student (final model)

v3 is a **new model**, not a continuation of v2. Training is in
[final_eval/v3/](final_eval/v3/).

- **Architecture:** DistilBERT encoder + a **word-retention head** (keep/drop each
  word) + a **span-criticality head**, 66,364,418 parameters in total.
- **Teacher targets:** saved **LLMLingua-2** compressions at 50% are aligned back to
  the original words to give a keep/drop label for each word. Ambiguous alignments
  are masked out. This gives 43,512 word targets.
- **Criticality targets:** our corrected soft span labels (11,953 span targets).
  Missing labels are ignored, not treated as "not critical".
- **Two matched arms:**

```text
Teacher-only (TO):          L = L_word
Teacher + criticality (CF): L = L_word + 0.2 × L_span
```

  Both arms start from the **same weights** with the **same data and settings**, so
  the only difference is the criticality loss. The span head only shapes the shared
  encoder during training; at inference, words are selected with the word head.
- **Training:** 4 epochs, batch 8, learning rate 3e-5, weight decay 0.01, dropout 0.1,
  10% warm-up, seed 42. Train / validation: 656 / 168 questions (639 / 113 families).
  Epoch chosen by lowest validation teacher loss (epoch 3 for TO, epoch 2 for CF),
  never by test accuracy. About 54 s (TO) and 81 s (CF) on one Kaggle T4.
- **Selection policy:** "word" vs "atomic span" selection was compared on development
  data using TO only (44 vs 42 correct of 64). Word selection was frozen for both arms.
- **No reinforcement learning or learned span-pair policy** is used.

### 8.5 Exact token budgets and long inputs

- A ratio *r* is a **ceiling**: compressed question tokens ≤ ⌊*r* × original tokens⌋,
  counted with the `cl100k_base` tokenizer. So **0.75 = keep at most 75%**, not delete 75%.
- Only the **question** is compressed, never the fixed instruction.
- The selector deletes low-priority words until the text fits, then adds words back
  if there is room, always keeping the original word order.
- Questions longer than 512 subwords use overlapping windows (overlap 64), and every
  word is checked to be covered exactly once.

---

## 9. Experimental setup

### 9.1 Reader LLMs (models that answer the compressed questions)

| Reader | Settings | Used in |
| --- | --- | --- |
| GPT-OSS-120B | temperature 0, 4,096 output tokens | Mid-eval, 160-question baseline study |
| DeepSeek-V4-Flash | — | Mid-eval only ("unseen" reader) |
| Qwen (`qwen-3.8-27b-fp8`) | temperature 0, 8,192 output tokens, reasoning effort low | Baseline study, follow-ups, **final v3 test (primary reader)** |
| Nemotron (`nemotron-3.5-super-vl-120b-a12b-nvfp4`) | temperature 0, 8,192 output tokens, thinking off | Post-hoc **unseen reader** (not a labeller) on both studies |

### 9.2 Evaluation cohorts

The studies use **different question sets**, so their numbers should not be merged
into one leaderboard.

| Study | Questions | Readers | Purpose |
| --- | --- | --- | --- |
| Mid-evaluation | per-dataset slices | GPT-OSS, DeepSeek | Early v1 results |
| **Baseline study** | 160 questions / 125 families | GPT-OSS, Qwen, Nemotron | v2 vs all external baselines |
| Checkpoint follow-up | ~739 questions | Qwen | v1 vs v2 scorer, same code |
| Component follow-up | 160 questions | Qwen | Hybrid vs scorer vs signal, bonus on/off |
| **Final v3 test** | **64 unseen families** (one question each: 6 GSM8K, 18 GSM-IC, 40 BBH) | Qwen (primary), Nemotron | v3 vs control vs v2 vs LLMLingua-2 |

For the final test, 32 development families were held out for policy selection.
Checkpoints, policy and reader settings were **frozen before** the test was run.

### 9.3 Baselines

- **LLMLingua-2**: learned token classifier (the strongest baseline)
- **LLMLingua**: perplexity-based with a small LM
- **Selective Context**: self-information pruning
- **Random deletion**: lower bound
- **Full question**: upper bound

External compressors use their official implementations. We search their native
settings for an output that meets the token ceiling ("budgeted"), so they may keep
slightly fewer tokens than the ceiling.

### 9.4 Metrics and statistics

- **Accuracy over all planned questions**: failed, missing or unparseable answers
  count as **wrong** (nothing is silently dropped).
- **Critical-span retention**: fraction of labelled-critical spans kept after compression.
- **Paired family bootstrap** for differences between methods (2,000 resamples for the
  final study, 1,000 for earlier studies). The **pre-declared primary test** is
  CF − TO at the 50% budget; all other comparisons are exploratory.
- A 95% interval that includes zero means **no established difference** (not "no effect").

---

## 10. Results

### 10.1 Can the labels be learned? **Yes.**

Same 13,855 family-held-out span occurrences:

| Predictor | ROC-AUC | Average precision | F1 (critical) | Brier (↓) |
| --- | ---: | ---: | ---: | ---: |
| **DistilBERT span scorer** | **0.9074** | **0.7133** | **0.6344** | **0.0606** |
| Feature ridge | 0.8217 | 0.5487 | 0.5422 | 0.0862 |
| Category prior | 0.7515 | 0.3574 | 0.0000 | 0.0998 |

- 95% bootstrap interval for the scorer's AUC: [0.897, 0.916].
- **Within-category AUC 0.848**: the model learns more than "numbers are important".
- This measures label prediction only, not compression quality.

![Scorer ROC](results/figures/scorer_roc.png)

### 10.2 Final v3 test (64 unseen families)

Full-question accuracy: **Qwen 59/64 (92.2%)**, **Nemotron 58/64 (90.6%)**.

| Method | Qwen 50% | Qwen 75% | Nemotron 50% | Nemotron 75% | Mean kept (50% / 75%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v3 + criticality (final)** | 27/64 (42.2%) | **55/64 (85.9%)** | 24/64 (37.5%) | **57/64 (89.1%)** | 0.494 / 0.743 |
| v3 teacher-only (control) | 24/64 (37.5%) | 53/64 (82.8%) | 25/64 (39.1%) | 51/64 (79.7%) | 0.494 / 0.743 |
| v2 grouped hybrid | 17/64 (26.6%) | 49/64 (76.6%) | 19/64 (29.7%) | 45/64 (70.3%) | 0.494 / 0.743 |
| v2 cheap reference | 15/64 (23.4%) | 49/64 (76.6%) | 17/64 (26.6%) | 45/64 (70.3%) | 0.494 / 0.743 |
| **LLMLingua-2** | **31/64 (48.4%)** | 53/64 (82.8%) | **29/64 (45.3%)** | 48/64 (75.0%) | 0.467 / 0.727 |

**Does criticality loss help? (Qwen, paired, 2,000 family-bootstrap resamples)**

| Budget | CF − TO | 95% interval | CF-only wins / TO-only wins |
| --- | ---: | ---: | ---: |
| **50% (primary)** | **+4.69 pp** | **[−4.69, +15.63]** | 7 / 4 |
| 75% (secondary) | +3.13 pp | [0.00, +7.81] | 2 / 0 |

- Both point estimates are positive, but **neither interval excludes zero**
  (exact paired tests: p = 0.55 and 0.50). The added value of criticality is **not proven**.
- Nemotron (post-hoc): CF − TO = −1.56 pp at 50% [−7.81, +3.13] and **+9.38 pp at 75%**
  [+3.13, +17.19].
- **v3 vs v2:** +15.6 pp at 50% [+1.6, +29.7] and +9.4 pp at 75% (Qwen). This compares
  the whole redesign, not just the criticality loss.
- **At 75%, v3 keeps 55 of the 59 questions answered correctly in full (93.2%)**
  while deleting about 25% of question tokens. At 50%, accuracy drops sharply for
  every method.

Correct answers by task (CF, Qwen):

| Task | n | CF @ 50% | CF @ 75% |
| --- | ---: | ---: | ---: |
| GSM8K | 6 | 1 | 3 |
| GSM-IC | 18 | 9 | 17 |
| Date understanding | 11 | 2 | 8 |
| Formal fallacies | 9 | 7 | 9 |
| Navigation | 2 | 2 | 1 |
| Object counting | 18 | 6 | 17 |

![Accuracy vs retention](results/v3/20261030/figures/accuracy_retention.png)
![Criticality ablation](results/v3/20261030/figures/criticality_ablation.png)

### 10.3 Efficiency

| Measurement | v3 CF | v3 TO | v2 hybrid | LLMLingua-2 |
| --- | ---: | ---: | ---: | ---: |
| Warm median compression time at 50% (T4 GPU) | **11.33 ms** | 11.94 ms | 47.90 ms | 109.99 ms |

- v3 is about **4× faster than v2** and **10× faster than LLMLingua-2**, and needs
  **no LLM calls** to compress.
- CPU benchmark (Apple M2, 4 threads, 160 questions × 3 repeats): v2 hybrid takes a median
  **90.2 ms** per question; 43.6 ms of that is DistilGPT2 surprisal and only 1.7 ms
  is word selection.
- Training: ~54 s (TO) / ~81 s (CF) on one T4.

---

## 11. Comparison with LLMLingua-2 and other baselines

### 11.1 Baseline study (160 questions / 125 families, 3 readers)

Every cell has 160 questions; failed or unparseable answers count as wrong.
Full-question accuracy: GPT-OSS 159/160, Qwen 158/160, Nemotron 158/160.

| Method | GPT-OSS 50% | GPT-OSS 75% | Qwen 50% | Qwen 75% | Nemotron 50% | Nemotron 75% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 original-style hybrid | 36.25 | 73.13 | 46.25 | 71.88 | 36.88 | 65.00 |
| v2 grouped hybrid | 36.88 | 73.13 | 46.25 | 73.13 | 38.13 | 65.63 |
| v2 cheap grouped reference | 31.25 | 71.25 | 40.63 | 72.50 | 33.13 | 65.63 |
| **LLMLingua-2** | **60.00** | **90.00** | **69.38** | **95.63** | **54.38** | **91.88** |
| LLMLingua | 11.25 | 26.25 | 12.50 | 35.63 | 8.75 | 26.88 |
| Selective Context | 30.00 | 74.38 | 31.25 | 77.50 | 22.50 | 69.38 |
| Random deletion | 21.25 | 36.88 | 17.50 | 42.50 | 16.88 | 32.50 |

- **LLMLingua-2 is best in every cell.** The grouped-hybrid − LLMLingua-2 intervals
  are all significantly negative.
- Our hybrid clearly beats random deletion and LLMLingua, and is close to Selective
  Context at 75%.
- All our outputs met their token ceilings, so the gap is not caused by budget violations.

![Two-reader accuracy](results/figures/two_reader_accuracy.png)

### 11.2 The central finding: more critical spans ≠ more correct answers

Same 160 questions at the 50% budget:

| Method | Critical spans kept | Tokens kept | GPT-OSS acc. | Qwen acc. |
| --- | ---: | ---: | ---: | ---: |
| v2 grouped hybrid | **302/380 (79.5%)** | ~0.496 | 36.9% | 46.3% |
| LLMLingua-2 | 267-270/380 (70.3-71.1%) | 0.469 | **60.0%** | **69.4%** |

Our compressor does what it was trained to do (keep spans that matter when removed
alone), but LLMLingua-2 still wins on accuracy while keeping *fewer* tokens.

**Why?** Our labels answer *"does removing this one span break the question?"*.
Compression asks *"after removing many spans, is enough information left?"*.
Two clues can each be redundant on their own, yet removing both makes the
question unsolvable. The compressed question also has to keep its operations and
answer format readable. Single-span criticality is a useful signal, but **not a
sufficient objective** for multi-span compression.

### 11.3 v3 vs LLMLingua-2 (64-family test)

| | 50% budget | 75% budget |
| --- | --- | --- |
| Qwen | LLMLingua-2 wins (31 vs 27) | v3 wins (55 vs 53), +3.1 pp [−6.3, +12.5] |
| Nemotron | LLMLingua-2 wins (29 vs 24) | v3 wins (57 vs 48), +14.1 pp [+3.1, +25.0] (post-hoc) |

v3 closes most of the gap and **wins at the moderate 75% budget**. LLMLingua-2 is
still better at aggressive 50% compression, so **no overall winner** is established.
v3 is about 10× faster.

---

## 12. Ablations and follow-up experiments

| Experiment | Setup | Result | What it tells us |
| --- | --- | --- | --- |
| **Mask vs real deletion** | 120 spans, deleted instead of `[MASKED]` | 112/116 eligible outcomes agree (**96.6%**) | Masking is a good stand-in for deletion of a single span |
| **v1 vs corrected v2 scorer** | Same compression code, Qwen, ~739 questions | Grouped hybrid 50%: 42.14% vs 41.19%; 75%: 71.45% vs 71.99%. All CIs include 0 | Fixing the labels didn't change downstream accuracy; 64-82% of compressed texts were identical |
| **Remove structural bonuses** | Qwen, 160 questions | Signal-only 50%: **−14.4 pp** [−24.0, −4.7]; scorer-only: −5.7 pp [−12.5, +0.7] | The hand-made number/question rules matter a lot; without them signal-only keeps only 78% of digit words (vs 93%) |
| **Scorer vs signal vs hybrid** | Qwen, 160 questions | 50%: 48.75 / 45.63 / 46.25%; 75%: 70.63 / 74.38 / 71.25% | No clear winner. With bonuses off, scorer beats signal by +12.0 pp [+0.6, +23.1] |
| **Reader repeatability** | Identical prompts across runs, temperature 0 | 99.32% same correctness (731 matches) | Hosted LLMs are not fully deterministic, so small differences can be noise |
| **Joint-deletion probe** | Span pairs that are each safe to delete alone | 1 of 14 structured pairs failed only when both were deleted (0 of 15 controls) | Small hint that span interactions matter; too small for a firm claim |

---

## 13. Mid-evaluation results and how our conclusions changed

### 13.1 What we reported at mid-evaluation (v1, 50% budget)

| Dataset | Method | GPT-OSS (labeller) | DeepSeek-V4-Flash (unseen) |
| --- | --- | ---: | ---: |
| GSM8K | Full prompt | 98.4% | 96.0% |
| | Hybrid / Scorer / Signal | 37.5 / 27.5 / 43.5% | 40.6 / 33.3 / 43.3% |
| | Random | 2.8% | 4.6% |
| GSM-IC | Full prompt | 98.4% | 98.4% |
| | Hybrid / Scorer / Signal | 31.5 / 16.8 / 25.6% | 35.9 / 23.4 / 35.9% |
| | Random | 3.8% | 3.1% |
| BBH | Full prompt | 98.8% | 97.8% |
| | Hybrid / Scorer / Signal | 41.0 / 33.5 / 43.0% | 19.9 / 19.0 / 19.0% |
| | Random | 35.2% | 15.2% |

*(Values as transcribed in [RESULTS.md](RESULTS.md) from the mid-evaluation slides.)*

Main mid-eval findings:

- Criticality-guided compression beat random deletion by up to **+38 points** (GSM8K).
- On GSM8K, the **unseen DeepSeek** reader did about as well as the labeller GPT-OSS
  (43.3% vs 43.5% for signal-only), suggesting criticality transfers across models
  **for math**. On BBH logic, the unseen reader was much worse (~20% vs ~40%).
- The **neural scorer did not significantly beat the simple heuristic signal**.
- At a **25% budget**, all methods collapsed to near-random accuracy, so ~50% looked
  like the practical floor.
- Keeping **all** critical spans was linked to **10-15 points higher accuracy**.
- **Intrinsic comparison** (no LLM answers, 924 prompts, 50% budget):

| Method | Critical-span retention ↑ | Perplexity (DistilGPT2) ↓ | ROUGE-L ↑ | Budget error ↓ |
| --- | ---: | ---: | ---: | ---: |
| LLMLingua | 0.918 | 79 | 0.943 | **0.435** (kept ~93% of tokens) |
| LLMLingua-2 | 0.757 | 1892 | 0.482 | 0.035 |
| Selective Context | 0.618 | 1681 | 0.610 | 0.012 |
| Ours (hybrid) | 0.799 | 1109 | 0.589 | 0.013 |
| Ours (scorer) | **0.834** | 382 | 0.612 | 0.013 |
| Ours (signal) | 0.710 | 1525 | 0.594 | 0.012 |
| Random | 0.480 | 749 | 0.666 | 0.011 |

  LLMLingua's high retention was not a fair win: it missed the 50% budget and kept ~93%.

### 13.2 What we changed for the final evaluation

| Gap at mid-eval | What we did |
| --- | --- |
| LLMLingua-family baselines only compared on intrinsic metrics | Ran **real downstream accuracy** for all baselines with checked token budgets. **LLMLingua-2 turned out stronger**, despite lower critical-span retention |
| Label quality issues | **Corrected v2 labels** (eligibility, deduplication, strict regrading) and retrained with family-disjoint folds |
| Mask vs real deletion unverified | Tested: 96.6% agreement |
| Neural vs heuristic null result | Component and bonus ablations; controlled v1-vs-v2 checkpoint study |
| Is criticality itself useful? | Built **v3** with a **matched teacher-only control** to isolate the criticality loss |
| Transfer to unseen readers | Added **Nemotron** as a post-hoc unseen reader |

The final conclusions are more cautious than at mid-eval, but rest on much
stronger, controlled evidence.

---

## 14. Answers to the research questions

| Question | Evidence | Answer |
| --- | --- | --- |
| **RQ1:** Which spans are critical? | Number 46.7%, negation 26.9% vs random 17.4%; large task differences | Numbers and negations matter most, but it **depends on the task**. No category is universally safe to delete |
| **RQ2:** Do LLMs agree? | 82-85% agreement, κ 0.49-0.58; only 60-68% on critical spans | **Substantial but imperfect**; criticality is partly model-specific |
| Can the labels be learned? | AUC 0.907 vs 0.822 (ridge) vs 0.752 (prior) | **Yes**, beyond simple features |
| **RQ3:** Does preserving critical spans improve compression? | Hybrid keeps more critical spans than LLMLingua-2 but is less accurate | **Not by itself**: single-span criticality ≠ multi-span sufficiency |
| Did fixing the labels help downstream? | v1 vs v2: all CIs include 0 | **No measurable gain** |
| Does criticality loss add value to a strong student? | CF − TO = +4.7 pp [−4.7, +15.6] | **Positive trend, not established** |
| Does v3 improve on v2? | 27 vs 17 (50%), 55 vs 49 (75%) | **Yes** (point estimates; exploratory) |
| Does v3 beat LLMLingua-2? | Loses at 50%, wins at 75% | **No overall winner**; v3 is ~10× faster |

---

## 15. Key takeaways

1. **Counterfactual masking gives a real, learnable signal.** It reflects meaningful
   structure (numbers in math, negation in logic) and a small model can predict it.
2. **Local sensitivity ≠ global sufficiency.** A compressor that faithfully keeps
   individually critical spans can still produce unanswerable questions. Future work
   should label and model **span interactions**.
3. **Strong baselines matter.** LLMLingua-2 looked weaker on intrinsic metrics at
   mid-eval but was the strongest method on real answers. Always evaluate downstream.
4. **Simple rules are strong.** The "keep numbers and the question sentence" bonuses
   were worth ~14 points; the neural scorer rarely beat a good heuristic.
5. **A fast, local compressor is achievable.** v3 runs in ~11 ms, needs no API, and
   keeps 86-89% accuracy at a 75% token budget.
6. **Careful evaluation changes conclusions.** Matched controls, family-held-out
   splits, exact token budgets, failures counted as wrong, and confidence intervals
   turned several early "wins" into honest, qualified results.

---

## 16. Limitations and future work

**Limitations**

- Final v3 results use **one training seed**, one primary reader (Qwen), two budgets,
  and only **64 test families** (unevenly spread; only 2 navigation questions,
  no new tracking/logical-deduction families).
- GPT-OSS and an earlier Qwen model were **also labellers**; Nemotron is the only
  fully unseen reader, and one reader can't prove broad transfer.
- 53% of critical votes came from unparseable or abstaining answers, so labels
  measure *operational* failure, not proven semantic necessity.
- Recovered labels came from a consensus-filtered team export; random controls are not
  exactly length-matched to curated spans.
- Short English benchmark questions only; real long-context prompts may behave differently.
- Hosted LLM answers can vary between runs (99.3% repeatability), so published
  scores are reproduced by **replaying saved answers**.

**Future work**

- Label and learn **span interactions** (pairs/groups of deletions), not single spans.
- Richer taxonomy for logic tasks (quantifiers, causal and temporal connectives).
- Sentence-level pruning for distractor-heavy inputs.
- Larger, pre-registered evaluation with more seeds and unseen reader families.

---

## 17. Compute and cost

- **LLM calls:** from an **INR 5,880 Jarvislabs credit grant**, about **INR 1,400** was
  used, only for hosted reader calls (qualification and evaluation).
- **Training and compression:** free **Kaggle T4** GPUs.
- Per-run returned-token estimates: INR 386.94 (earlier GPT-OSS/Qwen study incl. failed
  pilots), INR 63.36 (exploration), INR 126.28 (final v3 Qwen run).
- Cost controls: exact-query caching, request caps and spend guards. Estimates are
  not reconciled provider invoices.

---

## 18. Released models

| Model | Link |
| --- | --- |
| **Final: Symbiote v3 (teacher + criticality)** | [Pranav-Sriv/symbiote-v3-prompt-compressor](https://huggingface.co/Pranav-Sriv/symbiote-v3-prompt-compressor/tree/6cd33f01c38910bbd1688a07f958d8bb801a3029) (revision `6cd33f01c389`) |
| Corrected v2 span scorer (5 folds) | [Pranav-Sriv/reasoning-critical-span-scorer-v2](https://huggingface.co/Pranav-Sriv/reasoning-critical-span-scorer-v2) |
| Original v1 span scorer | [flashstep/reasoning-critical-span-scorer](https://huggingface.co/flashstep/reasoning-critical-span-scorer) |

The released v3 weights are tensor-for-tensor identical to the evaluated checkpoint,
and its standalone CPU loader reproduces **192/192** saved compressions. v3 needs its
own word/span-head loader, not the older span-scorer loader.

---

## 19. Repository layout

```text
src/                         Original (v1) pipeline
  dataset_creation/          01 load data → 02 extract spans → 03 counterfactual labeling → 04 consensus
  scorer/                    DistilBERT span scorer
  compressor/                Hybrid compressor, metrics, evaluation
  utils/                     API clients, answer matching
final_eval/                  Corrected v2 and final v3
  preparation/               Label recovery, regrading, family grouping, cohorts
  spans/, compressor/        Span extraction, exact token budgets, baselines
  scorer/                    v2 scorer training and HF export
  inference/, utils/         Reader clients, answer grading, paired statistics
  analysis/                  Agreement, audits, feature baselines, result tables
  v3/                        Final student: data, model, training, evaluation, report
  tests/                     Unit tests for the pipeline and analyses
notebooks/
  01_eda_counterfactuals     Label analysis
  02_train_scorer            Span scorer training
  03_main_compression        Main compression and baseline study
  04_followup_...            Checkpoint/component follow-ups (Kaggle)
  05_v3_students_kaggle      v3 training and evaluation (Kaggle)
results/                     All tables (CSV/JSON), figures and metadata
  span_analysis/             Criticality by category/task/labeller
  tables/                    Baseline study, agreement, compute
  followup/, followup_v2/    Checkpoint, component, bonus, mask/delete studies
  v3/20261030/               Final v3 results, figures, verification
reports/                     Mid-evaluation and final reports (PDF)
RESULTS.md                   Every result with confidence intervals and caveats
config.py                    Dataset-creation settings (datasets, labellers, categories)
```

Training data, model weights and raw LLM responses are **not in Git**
(`data/`, `models/` and `outputs/` are ignored).
[results/reproducibility.json](results/reproducibility.json) records where they are
and their hashes.

---

## 20. Using the model and reproducing results

**Use the final model.** Standalone instructions are on the
[Hugging Face model card](https://huggingface.co/Pranav-Sriv/symbiote-v3-prompt-compressor#use).
From this repo, with the completed run extracted locally:

```bash
python -m pip install -r final_eval/v3/requirements.txt
python -m final_eval.v3 infer --run-dir outputs/imports/v3_20261030_completed/run \
  --ratio 0.75 --text "Alice has 8 apples and gives away 3. How many apples remain?"
```

**Re-check the published scores** (no training, no API calls; checks saved files,
token budgets, grades and the primary interval):

```bash
python -m final_eval.v3.audit_return \
  --archive outputs/imports/v3_20261030_completed/symbiote_v3_results.zip \
  --status  outputs/imports/v3_20261030_completed/v3_status.json
```

**Re-run the experiments**

- **Dataset creation:** copy `.env.example` to `.env`, add API keys, then run the four
  scripts in `src/dataset_creation/` in order (`pip install -r requirements.txt` and
  `python -m spacy download en_core_web_sm` first).
- **v3 training and evaluation:** notebook `05_v3_students_kaggle.ipynb` on a Kaggle T4
  (GPU dependencies in [kaggle-requirements.txt](final_eval/v3/kaggle-requirements.txt)).
- **Earlier experiments:** notebooks 01-04 and the matching `final_eval/` modules.
- New LLM evaluations need your own API access, and fresh hosted answers may differ
  slightly from the saved ones.

---

## 21. Tech stack

Python · PyTorch · Hugging Face Transformers (DistilBERT, DistilGPT2) · spaCy ·
tiktoken (`cl100k_base`) · LLMLingua / LLMLingua-2 / Selective Context ·
hosted LLM APIs (GPT-OSS-120B, Qwen, GLM, DeepSeek, Nemotron via Groq, MotAPIs and
Jarvislabs) · Kaggle T4 GPUs · pandas / scikit-learn · paired family-level bootstrap
statistics · pytest
