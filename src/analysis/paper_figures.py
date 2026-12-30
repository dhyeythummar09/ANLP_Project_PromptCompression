"""Figure 1 of the paper and the breakdowns its text quotes, from the saved joint-deletion answers.

    python -m src.analysis.paper_figures
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.group_check import all_safe, touches_options
from src.utils.artifacts import atomic_json
from src.utils.statistics import cluster_ci

RUNS = {"Qwen": Path("outputs/joint_deletion_v1"), "DeepSeek": Path("outputs/readers/deepseek/joint"),
        "Gemma": Path("outputs/readers/gemma/joint")}
SUMMARIES = {"Qwen": ("joint_deletion/summary", "joint_deletion/matched_control"),
             "DeepSeek": ("readers/deepseek_joint", "readers/deepseek_matched_control"),
             "Gemma": ("readers/gemma_joint", "readers/gemma_matched_control")}
STYLE = {"Qwen": ("#257de0", "o"), "DeepSeek": ("#f47230", "s"), "Gemma": ("#00b894", "^")}
BINS = ((0, 9, "5–9"), (10, 13, "10–13"), (14, 99, "14–22"))
PROBLEMS = "data/processed/team_v2_20261021/problems.csv"


def rate(rows):
    failed = (~rows.correct).to_numpy(float)
    return {"questions": len(rows), "rate": float(failed.mean()), "ci95": list(cluster_ci(failed, rows.family.to_numpy()))}


def breakdown():
    questions = pd.read_csv(PROBLEMS, keep_default_na=False).set_index("uid").original_prompt
    result = {}
    for name, run in RUNS.items():
        table = all_safe(run)
        pieces = table.spans.map(len)
        touched = np.array([touches_options(s, questions[u]) for u, s in table.spans.items()])
        result[name] = {"pieces": {label: rate(table[pieces.between(low, high)]) for low, high, label in BINS},
                        "options_untouched": rate(table[~touched]), "options_touched": rate(table[touched])}
    return result


def main():
    parts = breakdown()
    atomic_json(Path("results/paper/readers/breakdown.json"), parts)
    print(json.dumps(parts, indent=1))
    load = lambda name: json.loads(Path(f"results/paper/{name}.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": "#898781", "axes.linewidth": 0.6,
                         "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.15), gridspec_kw={"width_ratios": [1.35, 1]}, sharey=True)
    for i, (name, (joint, control)) in enumerate(SUMMARIES.items()):
        color, marker = STYLE[name]
        joint, control, x = load(joint), load(control), [0, 1, 2, 3, 4]
        sets = [joint["by_k"][k] for k in ("2", "4", "8")] + [joint["all_safe"]]
        y = [0.0] + [100 * s["failure_rate"] for s in sets]
        low, high = ([0.0] + [100 * s["failure_ci95"][j] for s in sets] for j in (0, 1))
        shift = 0.07 * (i - 1)
        at = np.array(x) + shift
        left.errorbar(at, y, yerr=[np.subtract(y, low), np.subtract(high, y)], color=color, marker=marker, ms=4.5, lw=1.5, elinewidth=0.8, label=name)
        r, ci = 100 * control["matched_random_failure_rate"], [100 * v for v in control["matched_random_ci95"]]
        left.errorbar([5 + 2 * shift], [r], yerr=[[r - ci[0]], [ci[1] - r]], color=color, marker=marker, ms=4.5, mfc="white", elinewidth=0.8, lw=0)
        cells = list(parts[name]["pieces"].values())
        y = [100 * c["rate"] for c in cells]
        err = [[v - 100 * c["ci95"][0] for v, c in zip(y, cells)], [100 * c["ci95"][1] - v for v, c in zip(y, cells)]]
        right.errorbar(np.arange(3) + shift, y, yerr=err, color=color, marker=marker, ms=4.5, lw=1.5, elinewidth=0.8)
    left.axvline(4.5, color="#c3c2b7", lw=0.6, ls=(0, (3, 2)))
    left.set_xticks(range(6), ["1", "2", "4", "8", "all\nsafe", "random\ntext"])
    left.set_xlabel("Spans deleted together (each safe alone)")
    left.set_ylabel("Answers that break (%)")
    right.set_xticks(range(3), [b[2] for b in BINS])
    right.set_xlabel("Number of safe spans in the question (all deleted)")
    left.legend(frameon=False, loc="upper left", fontsize=7.5, handlelength=1.6)
    for axis in (left, right):
        axis.set_ylim(0, 70)
        axis.grid(axis="y", color="#e1e0d9", lw=0.5)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.4, w_pad=1.6)
    fig.savefig("paper/figures/joint.pdf")
    fig.savefig("outputs/joint_figure.png", dpi=220)


if __name__ == "__main__":
    main()
