# Does the joint-deletion finding hold on other readers and on long prompts?

Written on 30 December 2026, before any answer from the new readers. The user approved
800 INR in total for everything here. Results are reported whatever they show.

**Readers:** `gemma-4-31b-it` and `deepseek-v4.1-flash-1214`. Neither is from the model
families that made the span labels. Temperature 0, same prompt wrapper, 8,192 output
tokens at most, `reasoning_effort` low where the reader accepts it.

## 1. Same questions, new readers
The same 150 questions, spans, draws and seed as `outputs/joint_deletion_v1` (pool 24).
Each reader decides for itself which spans are safe alone. Then the matched random-text
control, unchanged.
- **Main (per reader):** how often deleting every individually safe span breaks the
  answer, and matched random text minus that.
- **Holds** on a reader if the all-safe failure rate's 95% interval lies wholly above the
  repeat-call noise rate. **Labels help** if the difference interval is above zero.

## 2. Long prompts
HotpotQA, distractor setting, validation split: ten paragraphs per question. Bridge
questions only (no yes/no answers), in a fixed hashed order, taken from 800 rows (eight
blocks of 100, evenly spaced through the split). A question counts for a reader only if
it answers correctly with the paragraphs and wrongly without them. Work is split into
equal shards by position in that order; each shard stops at its share of 100 such
questions, or runs out. (First written as
"at most 400 screened". Raised to all 632 after a trial on 11 questions, because DeepSeek
knew 9 of them without the paragraphs. Two questions had been fully answered by then.)
- Spans are whole sentences, at most 24 drawn at random per question. No labels are
  involved. Random sets, the all-safe set and rechecks are as above. The control deletes
  random whole sentences, safe or not, matched in total characters (three draws). Titles
  and the question itself are never deleted.
- An answer is correct if its numbers match the gold answer's and its word F1 with it is
  at least .6 (articles and punctuation dropped). Exact match is reported as a check.
- **Main:** as in 1.

## 3. Compression results on a second reader
(Moved from Gemma to DeepSeek after the part 1 pilot showed Gemma's cost per answer, and
before any part 3 answer.)
DeepSeek answers the 600 test questions with the prompts already made: original, fixed v3
(.40, .50, .60, .75), v4 (.50, .60) and LLMLingua-2 (.40, .50, .60, .75). All choosers stay as fitted
on Qwen's development answers. Compared at equal average tokens, target .50 main:
v4 minus fixed v3; v4 minus fixed LLMLingua-2; and v4 minus a rule that knows only the
question type.

If money runs short, the order of priority is 1, 2, 3.

## 4. Why do safe spans break together? (added before it was run)
Added on 30 December 2026 after reading a handful of failures by hand, which suggested that a span
can look safe because another deleted span backs it up. No answer below had been
collected. DeepSeek first, then Gemma if money allows; Qwen is left out for cost.

Used on every all-safe set that broke the answer both times it was asked.
- **Put one back:** restore each deleted span alone, keeping the rest deleted. Count how
  many different spans repair the answer by themselves.
- **Smallest breaking set:** go through the spans in a fixed random order, restoring each
  one for good if the answer stays broken without its deletion. What is left breaks the
  answer, and restoring any one of the spans tried last repaired it. Report its size.

Reading, fixed now: *specific facts* if at most a quarter of the spans repair it but at
least one does; *general damage* if more than half do; *spread out* if none does; else
*mixed*. A smallest breaking set of two or three spans supports the backup idea. Large
sets speak against it. Word overlap is not used as proof of a backup.

This comes before part 3 in priority.

## What was completed when the 800 INR ran out (30 December 2026)
- Part 1: complete on both readers, except Gemma's random-text control (231 of 444 sets, 79 of 148 questions). Finished later, see `docs/paper_last_runs_plan.md`.
- Part 2: DeepSeek 100 questions. Gemma 58, from four of the five shards; all four stopped at their cost limits.
- Part 4: 6 of DeepSeek's 24 broken sets.
- Part 3: not run.
No run was stopped because of its results.
