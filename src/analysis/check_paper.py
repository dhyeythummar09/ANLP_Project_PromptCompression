"""Every quoted result in paper/main.tex, rebuilt from the saved result files.

Each entry pairs a piece of the paper's text with the values it must show; the script rounds the saved
values the same way and fails if the text does not match.

    python -m src.analysis.check_paper
"""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

R = Path("results/paper")


def load(name):
    return json.loads((R / f"{name}.json").read_text(encoding="utf-8"))


def pct(value):
    """Percent with one decimal, halves away from zero, as in the text."""
    shown = Decimal(str(round(100 * value, 6))).quantize(Decimal("0.1"), ROUND_HALF_UP)
    return str(abs(shown) if shown == 0 else shown)


def signed(value):
    text = pct(value)
    return "$-$" + text[1:] if text.startswith("-") else text


def ci(pair):
    return rf"\ci{{{signed(pair[0])}}}{{{signed(pair[1])}}}"


def expected():
    joint = {"Qwen": load("joint_deletion/summary"), "DeepSeek": load("readers/deepseek_joint"), "Gemma": load("readers/gemma_joint")}
    control = {"Qwen": load("joint_deletion/matched_control"), "DeepSeek": load("readers/deepseek_matched_control"),
               "Gemma": load("readers/gemma_matched_control")}
    parts = load("readers/breakdown")
    # No repeated single deletion failed, so the one-sided 95% bound on the risk is 1 - .05^(1/n).
    repeats = [sum(d["all_safe"]["sets"] for d in joint.values()), joint["DeepSeek"]["all_safe"]["sets"]]
    risk = [1 - .05 ** (1 / n) for n in repeats]
    yield f"Zero failures in {repeats[0]} repeats, pooled over readers, allow a failure rate of at most {pct(risk[0])}\\%"
    yield f"would break at most {pct(1 - (1 - risk[0]) ** 11.8)}\\% of answers"
    yield f"a single reader alone would allow up to about {round(100 * (1 - (1 - risk[1]) ** 11.8))}\\%"
    for name, d in joint.items():
        a, c = d["all_safe"], control[name]
        cells = [str(a["sets"]), pct(d["single_failure_rate"]), pct(d["noise_floor"]), *(pct(d["by_k"][k]["failure_rate"]) for k in "248")]
        yield f"{name} & " + " & ".join(cells) + rf" & \textbf{{{pct(a['failure_rate'])}}} {ci(a['failure_ci95'])} & " \
              f"{pct(c['matched_random_failure_rate'])} {ci(c['matched_random_ci95'])} & {pct(c['difference'])} {ci(c['difference_ci95'])}"
        for part in ("numeric", "choice"):
            p = c[part]
            yield f"{name} & {pct(p['all_safe_failure_rate'])} & {pct(p['matched_random_failure_rate'])} & {pct(p['difference'])} {ci(p['difference_ci95'])}"
        o = parts[name]["options_untouched"]
        yield f"{pct(o['rate'])}\\% {ci(o['ci95'])}"
    for name in ("deepseek", "gemma"):
        d, kinder = load(f"readers/{name}_long_prompts")["main"], load(f"readers/{name}_long_prompts")["kinder_check"]["all_safe"]
        a, c = d["all_safe"], d["control"]
        cells = [str(a["sets"]), pct(d["single_failure_rate"]), pct(d["noise_floor"]), *(pct(d["by_k"][k]["failure_rate"]) for k in "248")]
        yield " & ".join(cells) + rf" & \textbf{{{pct(a['failure_rate'])}}} {ci(a['failure_ci95'])} & " \
              f"{pct(c['matched_random_failure_rate'])} & {pct(c['difference'])} {ci(c['ci95'])}"
        yield f"{pct(kinder['failure_rate'])}\\% {ci(kinder['failure_ci95'])}"
    exact = load("readers/gemma_long_prompts")["exact_match_check"]["all_safe"]
    yield f"{pct(exact['failure_rate'])}\\% {ci(exact['failure_ci95'])} on the {exact['sets']} questions"
    d = load("readers/deepseek_padded")
    a, c, gap, moved = (d["strict"][k] for k in ("all_safe", "matched_random", "random_minus_all_safe", "padded_minus_short"))
    yield f"Padded (1\\%) & DeepSeek & {a['questions']} & {pct(d['single_failure_rate'])} & {pct(d['repeat_call_failure_rate'])} & -- & -- & -- & " \
          rf"\textbf{{{pct(a['rate'])}}} {ci(a['ci95'])} & {pct(c['rate'])} {ci(c['ci95'])} & {pct(gap['rate'])} {ci(gap['ci95'])}"
    yield f"still break {pct(a['rate'])}\\% of the time"
    yield f"breaks {pct(a['rate'])}\\% {ci(a['ci95'])} of answers, against {pct(moved['second'])}\\% without padding (a change of {pct(moved['rate'])} points {ci(moved['ci95'])})"
    loose, same = d["lenient"]["padded_minus_short"], d["strict"]["same_words_padded_minus_short"]
    yield f"gives {pct(loose['first'])}\\% with padding and {pct(loose['second'])}\\% without (a change of {pct(loose['rate'])} points {ci(loose['ci95'])})"
    yield f"gives {pct(same['first'])}\\% against {pct(same['second'])}\\% ({pct(same['rate'])} points {ci(same['ci95'])})"
    short = load("readers/deepseek_joint")["all_safe"]
    yield f"Of the {d['all_safe_failed']} failures with padding, {d['all_safe_failed_twice']} failed again on a second call, against " \
          f"{round(short['reproducible_failure_rate'] * short['sets'])} of {short['failures']} without"
    n, o = (d["by_format"][k]["padded_minus_short"] for k in ("numeric", "choice"))
    yield f"{signed(n['rate'])} points {ci(n['ci95'])} on numeric and {signed(o['rate'])} {ci(o['ci95'])} on choice"
    kind = [load(f"readers/{n}_answer_check") for n in ("qwen", "deepseek", "gemma")]
    for rule in ("kind", "kind_cut_off_dropped"):
        a, b, c = (pct(k[rule]["all_safe"]) for k in kind)
        yield f"{a}\\%, {b}\\% and {c}\\%"
    g = load("readers/group_check")
    three = [g["pooled"], g["from"]["deepseek"], g["from"]["gemma"]]
    row = lambda key: [pct(x["failure_rate"][key]["rate"]) for x in three]
    yield "All safe spans deleted & " + " & ".join(row("all_safe"))
    yield "Random spans restored & " + " & ".join(row("unchecked"))
    yield "Group-checked & " + " & ".join(rf"\textbf{{{v}}}" for v in row("checked"))
    for key in ("unchecked_minus_checked", "all_safe_minus_checked"):
        yield "$-$ checked & " .replace("$-$", "$-$") + " & ".join(pct(x[key]["rate"]) for x in three)
        yield r"interval & " + " & ".join(ci(x[key]["ci95"]) for x in three)
    whole = g["pooled"]["over_all_prompts"]
    yield f"from {pct(whole['before']['rate'])}\\% to {pct(whole['after']['rate'])}\\% over all {whole['prompts']} prompts"
    yield f"difference {pct(whole['gain']['rate'])} points, {ci(whole['gain']['ci95'])}"
    k, o = g["kinder_grading"], g["options_untouched"]
    yield f"{pct(k['failure_rate']['all_safe']['rate'])}\\% (broken), {pct(k['failure_rate']['unchecked']['rate'])}\\% (random) and {pct(k['failure_rate']['checked']['rate'])}\\% (repaired)"
    yield f"{pct(k['unchecked_minus_checked']['rate'])} points {ci(k['unchecked_minus_checked']['ci95'])}"
    yield f"On the {o['prompts']} prompts with undamaged options it is {pct(o['unchecked_minus_checked']['rate'])} {ci(o['unchecked_minus_checked']['ci95'])}"
    grades, final = load("grading_check"), load("final_test")
    a, b = final["accuracy"]["v4@0.6"], final["accuracy"]["fixed@0.6"]
    assert pct(a["kept"]) == pct(b["kept"])
    yield f"where both keep {pct(a['kept'])}\\% and score {pct(a['accuracy'])}\\% and {pct(b['accuracy'])}\\%"
    kept = {m: v["kept"] for m, v in final["accuracy"].items()}
    for key, label in (("fixed@0.4", ".40"), ("fixed@0.5", ".50"), ("fixed@0.6", ".60"), ("fixed@0.75", ".75"), ("v4@0.5", ".50"),
                       ("v4@0.6", ".60"), ("llmlingua2@0.5", ".50"), ("llmlingua2@0.6", ".60"), ("llmlingua2@0.75", ".75")):
        yield f"{label} & {pct(kept[key])} & {pct(grades['strict']['accuracy'][key])} & {pct(grades['words']['accuracy'][key])}"
    lingua = load("after_test_lingua_budget")
    for target, label in (("0.5", ".50"), ("0.6", ".60")):
        key = f"llmlingua2_budget@{target}"
        yield f"{label} & {pct(lingua[target]['kept'])} & {pct(grades['strict']['accuracy'][key])} & {pct(grades['words']['accuracy'][key])}"
    gain = [lingua[t]["minus_fixed_at_same_cost"] for t in ("0.5", "0.6")]
    yield f"gains {pct(gain[1]['difference'])} points {ci(gain[1]['ci95'])} at .60; at .50 the gain of {pct(gain[0]['difference'])} is not clear {ci(gain[0]['ci95'])}"
    picks = load("after_test_span_head")["0.5"]["all_clues"]["picks"]
    yield "{} questions a budget of .40, {} of .50, {} of .60 and {} of .75".format(*(picks[r] for r in ("0.4", "0.5", "0.6", "0.75")))
    tasks = {m: v["by_task"] for m, v in final["accuracy"].items()}
    names = {"gsm8k": ("GSM8K", 188), "gsm_ic": ("GSM-IC", 40), "bbh_date_understanding": ("Date underst.", 62), "bbh_formal_fallacies": ("Formal fallacies", 62),
             "bbh_logical_deduction_three_objects": ("Logical deduct.", 62), "bbh_navigate": ("Navigation", 62),
             "bbh_object_counting": ("Object counting", 62), "bbh_tracking_shuffled_objects_three_objects": ("Object tracking", 62)}
    order = ("fixed@0.5", "v4@0.5", "llmlingua2@0.5", "fixed@0.6", "v4@0.6", "llmlingua2@0.6", "fixed@0.75", "llmlingua2@0.75")
    for key, (name, n) in names.items():  # saved shares are rounded, so go back to whole counts
        yield f"{name} & " + " & ".join(pct(round(tasks[m][key] * n) / n) for m in order)
    s, w = grades["strict"], grades["words"]
    yield f"$+{pct(s['labels_minus_teacher_only@0.5']['difference'])}$ {ci(s['labels_minus_teacher_only@0.5']['ci95'])}"
    yield f"${pct(s['labels_minus_teacher_only@0.75_deepseek']['difference'])}$ {ci(s['labels_minus_teacher_only@0.75_deepseek']['ci95'])}"
    yield f"gains {pct(s['v4_minus_fixed@0.5']['difference'])} points {ci(s['v4_minus_fixed@0.5']['ci95'])}"
    yield f"{pct(s['v4_minus_fixed@0.6']['difference'])} {ci(s['v4_minus_fixed@0.6']['ci95'])} at .60"
    flip = lambda x: (pct(-x["difference"]), ci([-x["ci95"][1], -x["ci95"][0]]))
    yield "{} points {} at .50".format(*flip(s["v4_minus_llmlingua2@0.5"]))
    yield "{} {} at .60".format(*flip(s["v4_minus_llmlingua2@0.6"]))
    yield "{} {} and".format(*flip(w["v4_minus_llmlingua2@0.5"]))
    yield "${}$ {}".format(*flip(w["v4_minus_llmlingua2@0.6"]))
    same = {r: grades["strict"][f"fixed_minus_llmlingua2_same_cost@{r}"] for r in (0.5, 0.75)}
    yield f"($+{pct(same[0.75]['difference'])}$ {ci(same[0.75]['ci95'])})"
    yield "by {} points at .50 {}".format(*flip(same[0.5]))
    yield from seeds(final["criticality_minus_teacher_only"], load("readers/deepseek_labels75")["labels_minus_teacher_only"])
    rest = [grades["strict"][f"v4_minus_fixed_without_counting_tracking@{r}"] for r in (0.5, 0.6)]
    extra = grades["strict"]["v4_net_extra_correct@0.5"]
    yield f"supply {extra['counting_and_tracking']} of the {extra['all']} net extra correct answers"
    yield f"the gains are {pct(rest[0]['difference'])} {ci(rest[0]['ci95'])} and {pct(rest[1]['difference'])} points {ci(rest[1]['ci95'])}"
    cut = load("after_test_threshold")
    a, b, c, d = (cut[k] for k in ("v3@0.5", "v3@0.6", "llmlingua2@0.5", "llmlingua2@0.6"))
    yield f"(${pct(a['gain']['difference'])}$ {ci(a['gain']['ci95'])} at .50, ${pct(b['gain']['difference'])}$ {ci(b['gain']['ci95'])} at .60)"
    lead = [x["chooser_minus_threshold"] for x in (a, b, c, d)]
    yield f"leads it by {pct(lead[0]['difference'])} {ci(lead[0]['ci95'])} and {pct(lead[1]['difference'])} points {ci(lead[1]['ci95'])}"
    yield f"($+{pct(lead[2]['difference'])}$ {ci(lead[2]['ci95'])} and $+{pct(lead[3]['difference'])}$ {ci(lead[3]['ci95'])})"
    more = load("readers/deepseek_labels75")
    yield f"({more['asked']:,} prompts)"
    kind = load("after_test_type_only")
    a, b = kind["v3@0.5"], kind["v3@0.6"]
    yield f"gains {pct(a['type_only']['gain']['difference'])} and {pct(b['type_only']['gain']['difference'])}"
    yield f"$+{pct(a['chooser_minus_type_only']['difference'])}$ {ci(a['chooser_minus_type_only']['ci95'])} and ${pct(b['chooser_minus_type_only']['difference'])}$ {ci(b['chooser_minus_type_only']['ci95'])}"
    yield f"gains {pct(a['chooser_within_type']['difference'])} {ci(a['chooser_within_type']['ci95'])} and {pct(b['chooser_within_type']['difference'])} points {ci(b['chooser_within_type']['ci95'])}"
    yield "by {} points {}".format(*flip(kind["llmlingua2@0.5"]["chooser_minus_type_only"]))
    pick = load("after_test_pick_version")
    c, d = (pick[t]["clues_and_structure"]["minus_llmlingua2_at_same_cost"] for t in ("0.5", "0.6"))
    e = pick["0.5"]["type_only"]["minus_llmlingua2_at_same_cost"]
    yield f"by {pct(c['difference'])} {ci(c['ci95'])} and {pct(d['difference'])} points {ci(d['ci95'])}"
    yield f"gains {pct(e['difference'])} {ci(e['ci95'])}"
    head = load("after_test_span_head")["0.5"]["span_head_contribution"]
    yield f"contribute ${pct(head['difference'])}$ points {ci(head['ci95'])} at .50"
    kinds = load("readers/repair_kinds")
    for key, label in (("negation", "Negation"), ("answer option", "Part of an answer option"), ("number", "Number"), ("name", "Name"), ("other", "Other")):
        k = kinds["kinds"][key]
        yield f"{label} & {k['spans']} & {round(k['spans'] * k['restored_rate'])} & {pct(k['restored_rate'])}"
    yield f"All & {kinds['restored'] + kinds['other']} & {kinds['restored']} & {pct(kinds['restored'] / (kinds['restored'] + kinds['other']))}"
    yield from earlier_tests()
    yield from cost()
    tests = sum(d["all_safe"]["sets"] for d in joint.values())  # one repeated single deletion per question
    bound = 1 - 0.05 ** (1 / tests)
    yield f"Zero failures in {tests} repeats"
    yield f"at most {pct(bound)}\\% per deletion"
    yield f"at most {pct(1 - (1 - bound) ** 11.8)}\\% of answers"
    yield f"({pct(min(d['all_safe']['failure_ci95'][0] for d in joint.values()))}\\% or more)"
    errors = load("label_errors")
    yield f"{errors['counted_critical']} critical votes were saved API error messages"


def earlier_tests():
    """The 160-question, 64-question and V1/V2 tests."""
    kept = load("critical_kept")
    base = pd.read_csv("results/tables/full_cohort/accuracy.csv").query("source_dataset == 'ALL'").set_index(["eval_model", "method", "target_ratio"]).accuracy
    for method, name in (("grouped_hybrid", "V2 hybrid (ours)"), ("ours", "V2, single words"), ("grouped_signal", "V2, no scorer"), ("llmlingua_budgeted", "LLMLingua"),
                         ("llmlingua2_budgeted", "LLMLingua-2"), ("selective_context_budgeted", "Selective Context"), ("random", "Random")):
        cells = [pct(base[reader, method, r]) for reader in ("gpt-oss-120b", "qwen-3.8-27b-fp8") for r in (0.5, 0.75)]
        cells += [pct(kept["accuracy_nemotron"][f"{method}@{r}"]) for r in (0.5, 0.75)]
        yield f"{name} & " + " & ".join(rf"\textbf{{{c}}}" if name == "LLMLingua-2" else c for c in cells)
    v2, single = kept["nemotron_v2@0.5"], kept["qwen_single_words@0.5"]
    a, b = v2["all_kept"], v2["some_lost"]
    yield f"In {a['questions']} of them V2 keeps every critical span at .50, and Nemotron still fails {a['failed']} " \
          f"({pct(a['rate'])}\\% {ci(a['ci95'])}; {pct(kept['nemotron_v2_words@0.5']['all_kept']['rate'])}\\% under lenient grading)"
    yield f"it fails {pct(b['rate'])}\\% {ci(b['ci95'])}"
    a, b = single["all_kept"], single["some_lost"]
    yield f"the rates are {pct(a['rate'])}\\% {ci(a['ci95'])} and {pct(b['rate'])}\\% {ci(b['ci95'])}"
    lenient = kept["accuracy_nemotron_words"]
    yield f"leads V2 by {pct(lenient['llmlingua2_budgeted@0.5'])}\\% to {pct(lenient['grouped_hybrid@0.5'])}\\% at .50"
    pair = pd.read_csv("results/tables/full_cohort/paired.csv").set_index(["eval_model", "target_ratio", "focus", "other"])
    a, b = (pair.loc[(reader, 0.5, "grouped_hybrid", "grouped_signal")] for reader in ("gpt-oss-120b", "qwen-3.8-27b-fp8"))
    yield f"by {pct(a.difference)} points at .50 with GPT-OSS {ci([a.ci_lo, a.ci_hi])} and with Qwen {ci([b.ci_lo, b.ci_hi])}"
    old = pd.read_csv("results/followup/old_vs_v2_qwen/summary.csv").set_index(["method", "target_ratio"]).loc["grouped_hybrid"]
    yield f"{pct(old.historical_accuracy[0.5])}\\% and {pct(old.v2_accuracy[0.5])}\\% at .50"
    yield f"{pct(old.historical_accuracy[0.75])}\\% and {pct(old.v2_accuracy[0.75])}\\% at .75"
    small = pd.read_csv("results/v3/20261030/test/paired.csv").set_index(["a", "b", "ratio"])
    student = "student_teacher_cf_word"
    for r, label in ((0.5, ".50"), (0.75, ".75")):
        row = small.loc[(student, "student_teacher_only_word", r)]
        yield f"{label} & Qwen & 64 & $+{pct(row.delta)}$ {ci([row.ci_low, row.ci_high])}"
    row = small.loc[(student, "v2_grouped_hybrid", 0.5)]
    yield f"beats V2 by {pct(row.delta)} points at .50 with Qwen {ci([row.ci_low, row.ci_high])}"
    speed = {x["method"]: x["median_milliseconds"] for x in json.loads(Path("results/v3/20261030/metadata/benchmark.json").read_text(encoding="utf-8"))["results"]}
    for method, value in speed.items():
        if method != "v2_grouped_signal":  # not quoted
            yield f"{pct(value / 100)}\\,ms"


def seeds(low, high):
    """Mean and t-interval over the three training seeds (t = 4.303 for two degrees of freedom)."""
    spans = []
    for block in (low, high):
        x = pd.Series([v["difference"] for v in block["by_seed"].values()])
        half = 4.302653 * x.std() / len(x) ** 0.5
        spans.append((pct(x.mean() - half), pct(x.mean() + half)))
    yield f"spans ${spans[0][0]}$ to {spans[0][1]} points at .50 and ${spans[1][0]}$ to {spans[1][1]} at .75"


def cost():
    """Compression time of V3/V4 on a CPU, and what the reader reads and writes."""
    time, tokens = load("v4_timing"), load("reader_tokens")
    yield f"from {pct(time['v3']['median_ms'] / 100)} to {pct(time['v4']['median_ms'] / 100)}\\,ms"
    whole = lambda pair: rf"\ci{{{pair[0]:.0f}}}{{{pair[1]:.0f}}}"
    full, v4, lingua = tokens["original@1.0"], tokens["v4@0.5"], tokens["llmlingua2@0.5"]
    yield f"reads {full['tokens_in'] - v4['tokens_in']:.0f} fewer tokens per question but writes {v4['extra_out']['difference']:.0f} more {whole(v4['extra_out']['ci95'])}"
    yield f"with {lingua['extra_out']['difference']:.0f} more {whole(lingua['extra_out']['ci95'])}"
    yield f"a median of {v4['both_correct']['extra_out_median']:.0f} tokens"
    yield f"({tokens['fixed@0.75']['extra_out']['difference']:.0f} tokens for V3)"
    yield f"average {full['tokens_in']:.0f} input tokens"
    for key, row in tokens.items():
        if "@" in key:
            extra = "--" if key == "original@1.0" else f"+{row['extra_out']['difference']:.0f} {whole(row['extra_out']['ci95'])}"
            yield f"& {row['tokens_in']:.0f} & {row['tokens_out']:.0f} & {extra} & {row['seconds_median']:.1f}"


def main():
    text = re.sub(r"\s+", " ", Path("paper/main.tex").read_text(encoding="utf-8"))
    wanted = [re.sub(r"\s+", " ", e) for e in expected()]
    missing = [e for e in wanted if e not in text]
    print(f"{len(wanted) - len(missing)} of {len(wanted)} quoted results match")
    for e in missing:
        print("MISSING:", e)
    raise SystemExit(bool(missing))


if __name__ == "__main__":
    main()
