"""Every quoted result in paper/main.tex, rebuilt from the saved result files.

Each entry pairs a piece of the paper's text with the values it must show; the script rounds the saved
values the same way and fails if the text does not match.

    python -m src.analysis.check_paper
"""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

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
    kept = {m: v["kept"] for m, v in final["accuracy"].items()}
    for key, label in (("fixed@0.4", ".40"), ("fixed@0.5", ".50"), ("fixed@0.6", ".60"), ("fixed@0.75", ".75"), ("v4@0.5", ".50"),
                       ("v4@0.6", ".60"), ("llmlingua2@0.5", ".50"), ("llmlingua2@0.6", ".60"), ("llmlingua2@0.75", ".75")):
        yield f"{label} & {pct(kept[key])} & {pct(grades['strict']['accuracy'][key])} & {pct(grades['words']['accuracy'][key])}"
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
    seed = final["criticality_minus_teacher_only"]["by_seed"]
    yield f"$+{pct(seed['44']['difference'])}$ at .50, {ci(seed['44']['ci95'])}"
    more = load("readers/deepseek_labels75")
    yield f"({more['asked']:,} prompts)"
    kind = load("after_test_type_only")
    a, b = kind["v3@0.5"], kind["v3@0.6"]
    yield f"gains {pct(a['type_only']['gain']['difference'])} and {pct(b['type_only']['gain']['difference'])}"
    yield f"$+{pct(a['chooser_minus_type_only']['difference'])}$ {ci(a['chooser_minus_type_only']['ci95'])} and ${pct(b['chooser_minus_type_only']['difference'])}$ {ci(b['chooser_minus_type_only']['ci95'])}"
    head = load("after_test_span_head")["0.5"]["span_head_contribution"]
    yield f"${pct(head['difference'])}$ {ci(head['ci95'])} at .50"
    kinds = load("readers/repair_kinds")
    for key, label in (("negation", "Negation"), ("answer option", "Part of an answer option"), ("number", "Number"), ("name", "Name"), ("other", "Other")):
        k = kinds["kinds"][key]
        yield f"{label} & {k['spans']} & {round(k['spans'] * k['restored_rate'])} & {pct(k['restored_rate'])}"
    yield f"All & {kinds['restored'] + kinds['other']} & {kinds['restored']} & {pct(kinds['restored'] / (kinds['restored'] + kinds['other']))}"
    errors = load("label_errors")
    yield f"{errors['counted_critical']} critical votes were saved API error messages"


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
