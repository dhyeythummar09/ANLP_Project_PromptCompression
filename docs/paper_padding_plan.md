# Does prompt length alone remove the joint-deletion effect?

Written on 1 January 2027, before any answer was collected. Budget: at most
120 INR. Results are reported whatever they show.

**Why:** deleting every individually safe span broke 18.9% of DeepSeek's answers on short
questions but 10.0% on HotpotQA. Those two tests differ in length, in task and in the unit
of deletion. Here only the length changes.

**Reader:** `deepseek-v4.1-flash-1214`, same settings as before.

**Questions:** the 148 short questions DeepSeek answered correctly in the finished run
(`outputs/readers/deepseek/joint`), with the same candidate spans.

**Padding:** ten unrelated HotpotQA paragraphs (about 940 words) placed before the
question, in the same layout as our long prompts ("Paragraphs: ... Question: ..."). Each
question gets the paragraphs of a different HotpotQA item, chosen by a fixed hash. Only
spans of the question are deleted. The padding is never touched.

**Steps, per question:** the padded prompt in full (dropped if wrong); each candidate
deleted alone in the padded prompt; one safe span asked a second time; all spans that were
safe *in the padded prompt* deleted together, asked again if wrong; three random deletions
from the question, matched in piece lengths and amount; and the set that was all-safe in
the *short* prompt, deleted from the padded one. Sets of 2, 4 and 8 are left out for cost.

## What is compared
- **Main:** all-safe failure rate in the padded prompt, minus the rate in the short prompt,
  paired by question, 95% family bootstrap. Strict grader, as in the short run.
- **Holds when padded** if the padded rate's whole 95% interval lies above the repeat-call
  failure rate (the rule used for the other readers).
- Also reported: random text minus all-safe in the padded prompt; the lenient grader; and
  the short prompt's own all-safe set deleted from both prompts (same words, only the
  length differs).

## How it will be read, fixed now
- Holds, and the difference interval includes zero: the effect survives added length; we
  found no change, but could only have seen a large one (the interval will be roughly
  plus or minus 9 points).
- Holds, and the difference lies below zero: length weakens the effect but does not remove it.
- Does not hold: length alone can remove the effect.
Padding is irrelevant by construction and never deleted, so this does not test deleting
from long prompts whose parts all matter.

Twelve shards of at most 10 INR each. If money runs out, finished questions are reported
and the number is stated.

## Change during the run (1 January 2027, before any result was looked at)
Six shards reached their 10 INR share while the other six had money over: 103 INR spent,
137 of 148 questions finished. The remaining 11 questions are finished on three ledgers of
5.5 INR each (total still below 120), reusing the answers already paid for.
