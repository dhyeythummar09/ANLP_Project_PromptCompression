# Two checks added after the final test

Written on 29 December 2026, after the final-test results were known and before either
check below was run. The paper must describe both as added after the test. The locked
plan and its results (`paper_final_test_plan.md`, `results/paper/final_test.json`) do
not change.

Both use the same recipe as v4: a logistic model fitted on the 150 development
questions only, one price per token set on those questions, then one budget (.40, .50,
.60 or .75) per test question. Comparisons are at equal average tokens kept, paired by
question, with 95% family bootstrap intervals. Target .50 is the main one, .60 is second.

## 1. Does the span head help the chooser?
Refit the chooser without the span head's four clues (`risk_mean`, `risk_mass_lost`,
`risk_max`, `risk_mean_deleted`). Report the gain with all clues minus the gain without
them. The span head helps only if that interval is above zero. A chooser without the
word head's four clues is reported beside it for scale. No new reader calls.

## 2. Does choosing the budget also help LLMLingua-2?
LLMLingua-2 picks the words; the chooser picks the budget. The clues are the same 16,
computed on what LLMLingua-2 deleted (words matched back to the source, earliest match
when a word repeats), with v3's two heads supplying the scores. Compared with fixed
LLMLingua-2, read off its own curve at the same average tokens. It helps only if that
interval is above zero.

New reader calls: LLMLingua-2 on the development questions (four budgets) and on the
test questions at .40. The other test answers are reused. Cap: 350 INR.

Both are reported whatever they show.

## 3. Can a small model pick the better shortened prompt? (exploratory)
Added on 30 December 2026, before it was run. No new reader calls.

Each question has eight versions: v3 and LLMLingua-2 at .40, .50, .60 and .75. A
logistic model scores each whole version, and one price per token picks one version per
question. Everything is fitted on the 150 development questions.

Two clue sets are tried: the 16 clues plus which compressor made the version, and the
same plus five clues about structure (option letters, the question sentence, names,
relation words, longest deleted run). The one with the lower out-of-family log loss on
the development questions is used. Both are reported.

Main comparison: against fixed LLMLingua-2 at the same average tokens, target .50 (.60
is second), 95% family bootstrap. Also reported: the budget-only LLMLingua-2 chooser
(check 2), and a picker that knows only the question type.

**Go:** the main interval is above zero and the picker beats the type-only picker by point
estimate. **Otherwise stop.** The 600 test questions have been used several times, so
even a go needs new questions before the paper can claim it.
