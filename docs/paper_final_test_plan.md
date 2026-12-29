# Final test plan (fixed before any final-test answer)

**Questions:** the 600 in `results/paper/question_split.json` (`test`). None shares a
question family with the original 1,000 or with the 150 development questions.
**Reader:** `qwen-3.8-27b-fp8`, temperature 0, same prompt and grader as v3.
A missing or unreadable answer counts as wrong.

## Main comparison
v4 (target .50) minus fixed-budget v3, **at the same average share of tokens kept**.
The fixed-budget accuracy is read off v3's own curve (.40, .50, .60, .75) at v4's
actual average. Paired by question, 95% family bootstrap.

v4 is `results/paper/v4_budget_model.json`, fitted on the 150 development questions
only. It will not be refitted.

## Secondary comparisons
1. The same at target .60.
2. v4 against LLMLingua-2 (.50, .60, .75), also at equal average tokens.
3. v3 with criticality minus teacher-only at .50, three retrained seeds (42, 43, 44).

These are reported whatever they show, with the per-task tables.

## Already decided on development data
- Stepwise rescoring (track 1B): 6.0 points worse at .50 (95% CI -14.0 to +1.3). Dropped.
- Stopping on summed span-head risk (track 3A): +3.3 points (-5.1 to +10.6). Not taken forward.
- Learned per-question budget: +7.3 points (+0.2 to +14.9) out of family. Taken forward.
