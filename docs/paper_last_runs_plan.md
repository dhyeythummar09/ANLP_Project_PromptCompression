# Last paid runs before drafting

Written on 30 December 2026, before any answer below was collected. The user approved 300 INR
in total. Priority if money runs short: 1, 2, 3. Everything is reported whatever it shows.
Readers, settings and grader are those of `docs/paper_readers_plan.md`.

## 1. Does training on our labels help when 75% is kept?
The 600-question, three-seed comparison was only run at .50. At .75 the evidence is 64 questions
and one seed, where Nemotron (looked at afterwards) favoured the labels by 9.4 points.
- The six retrained models (teacher-only and teacher + labels; seeds 42, 43, 44) compress the 600
  test questions at .75. DeepSeek answers every prompt where the two models of a seed differ.
  Where they give the same text the difference is zero by definition and nothing is asked.
- **Main:** labels minus teacher-only accuracy, averaged over seeds, over all 600 questions, 95%
  family bootstrap. **Labels help** if the interval is above zero. Each seed is also reported.

## 2. Does checking the group fix joint deletion, and does the fix carry over?
Shrinking an input by repeated checking is known (delta debugging, QuickXplain; for prompts
arXiv 2609.36289). This tests that known fix; it is not claimed as new.
- **Prompts:** every all-safe set that broke the answer the first time it was asked, for DeepSeek (28)
  and Gemma (39), from the finished part 1 runs.
- **Search, on the reader that owns the set:** put pieces back until the answer is right, by bisection over
  one fixed random order, keeping the few pieces that are needed. It assumes that putting more back
  never hurts; the returned prompt itself was always answered correctly once.
- **Transfer (main):** the *other* reader answers (a) all safe pieces deleted, (b) the group-checked
  prompt, (c) three unchecked prompts that put random pieces back, at least as many pieces and at
  least as much text as (b). Only questions the other reader answers correctly in full count.
- **Main:** failure rate of (c) minus (b) on the other reader, both directions pooled, 95% family
  bootstrap. **The check carries over** if the interval is above zero. (a) minus (b), and each
  direction, are secondary. About 67 prompts: a 20-point gain would probably show, a 10-point gain
  probably would not, so a null result does not mean there is no gain.
- **Over all prompts (secondary):** the other reader's failure rate on all of the first reader's
  all-safe prompts before and after the check. Prompts that never broke are unchanged by it. Where the
  other reader has already answered the identical prompt in part 1, that answer is reused.

## 3. Rest of Gemma's random-text control
The remaining 69 of 148 questions, with the sets and rules already fixed in part 1.

## Outcome (30 December 2026)
1. **Labels at .75:** no gain. -0.1 points (95% CI -0.8 to 0.7), 600 questions, three seeds, DeepSeek. Same under
   both kinder grading rules (`results/paper/grading_check.json`).
2. **Group check:** the main test **missed its rule**: unchecked minus checked is +12.9 points (-0.5 to 25.6), 67
   prompts. Secondary: failures of the broken prompts fall from 70.1% to 37.3% on the other reader (+32.8, 16.9 to 47.2),
   and over all 292 prompts from 26.7% to 19.2% (+7.5, 3.4 to 11.7). No answers were added after seeing this.
   The options-untouched and kinder-grading breakdowns were added before the transfer answers were scored.
3. **Gemma's random text:** complete, 444 sets on 148 questions. Random text 54.1% against
   26.4% for the safe pieces, difference 27.7 points (18.9 to 36.0).

Spent: 179 INR of 300, by the project's own counter.
