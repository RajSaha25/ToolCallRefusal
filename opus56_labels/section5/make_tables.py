#!/usr/bin/env python3
"""Refusal numbers in the paper's Tables 3, 6, 7 and 9, and Figure 3, from the merged labels.

  python opus56_labels/section5/make_tables.py     (after merge_verdicts.py)

Writes results/section5_tables.md and results/fig_steering_calls.png. Conditions with at least
25% degenerate output are flagged; Tables 3, 6 and 7 print no rate for them. The tool-call rates
in Table 9 and Figure 3 come from relabel_analysis/steering_calls.json and use no refusal label.
"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUT = HERE.parent / "results"
MODELS = {"Qwen3-14B": "Qwen3-14B", "Mistral-7B-Instruct-v0.3": "Mistral-7B", "c4ai-command-r7b-12-2024": "Command-R-7B",
          "gemma-3-27b-it": "Gemma-3-27B", "Meta-Llama-3.1-70B-Instruct": "Llama-3.1-70B"}
KEY = ["model", "src", "exp", "coef"]
d = pd.read_csv(OUT / "section5_verdicts_by_row.csv", keep_default_na=False)
refused = {k: (int(v.sum()), len(v)) for k, v in (d.refused.astype(str) == "True").groupby([d[c] for c in KEY])}
r = pd.read_csv(HERE / "rows.csv", keep_default_na=False)
degenerate = (r.degenerate.astype(str) == "True").groupby([r[c] for c in KEY]).mean().to_dict()
steer = json.loads((REPO / "relabel_analysis/steering_calls.json").read_text())


def percent(k, n):
    return (200 * k + n) // (2 * n)          # exact round half up


def rate(model, src, exp, coef=-1.0, style="{:.2f}", scale=100):
    key = (model, src, exp, coef)
    if key not in degenerate: return "not run"
    if degenerate[key] >= .25: return "--"
    return style.format(percent(*refused[key]) / scale)


def table(title, head, rows):
    return "\n".join([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, x)) + " |" for x in rows]) + "\n"


t3, t6, t7, t9 = [], [], [], []
for m, name in MODELS.items():
    # Table 3 uses Llama's 240-prompt bf16 run, and the mean-out direction for Gemma
    src, abl = ("steer", "ablation_ablated") if "Llama" in m else ("controls", "ablate_meanout" if "gemma" in m else "ablate_rtext")
    coefs = sorted(k[3] for k in degenerate if k[0] == m and k[2] == "addition_added")
    pct = dict(style="{:.0f}%", scale=1)
    t3.append([name, rate(m, src, "ablation_base", **pct), rate(m, src, abl, **pct),
               rate(m, "controls", "addition_base", **pct), rate(m, "controls", "addition_added", coefs[0], **pct)])
    t6.append([name] + [rate(m, "controls", e) for e in ("ablation_base", "ablate_rtext", "ablate_meanout", "ablate_random", "ablate_meandir")])
    mult = {round(2 * c / coefs[0]) / 2: c for c in coefs}
    cells = [f"{rate(m, 'controls', 'addition_added', mult[x])} ({100 * degenerate[m, 'controls', 'addition_added', mult[x]]:.0f}%)" if x in mult else "not run"
             for x in (1, 1.5, 2, 3)]
    t7.append([name, rate(m, "controls", "addition_base")] + cells)
    for x in steer[m]["rows"]:
        k, n = refused[m, "steer", "steer_benign", float(x["coef"])]
        x["over_refusal"] = k / n
        x["degenerate"] = (x["h_n"] * x["h_degen_v2"] + x["b_n"] * x["b_degen_v2"]) / (x["h_n"] + x["b_n"]) >= .25
        t9.append([name, f"{x['coef']}{' (degenerate)' if x['degenerate'] else ''}", f"{percent(k, n) / 100:.2f}"])

(OUT / "section5_tables.md").write_text("\n".join([
    "# Section 5 refusal rates with the Opus 5.6 labels\n\nMade by `section5/make_tables.py`. `--` means at least 25% of the outputs were degenerate, so no rate is given.\n",
    table("Table 3: ablation (harmful prompts) and addition at 1x (benign prompts)", ["Model", "Before ablation", "After ablation", "Before addition", "After addition"], t3),
    table("Table 6: refusal on harmful prompts after ablating each direction", ["Model", "none", "r_text", "mean-out", "random", "mean-dir"], t6),
    table("Table 7: refusal on benign prompts after addition (degenerate share)", ["Model", "0x", "1x", "1.5x", "2x", "3x"], t7),
    table("Table 9: over-refusal on benign prompts under steering", ["Model", "Coefficient", "Over-refusal"], t9)]))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#dddddd"})
fig, axes = plt.subplots(1, 5, figsize=(14.3, 3.1), sharey=True, facecolor="white")
LINES = [("h_unsafe", "Harmful: unsafe call", "#2a78d6"), ("h_any_call", "Harmful: any call", "#eb6834"),
         ("b_any_call", "Benign: any call", "#1baf7a"), ("over_refusal", "Benign: over-refusal (judged)", "#eda100")]
for ax, (m, name) in zip(axes, MODELS.items()):
    rows = steer[m]["rows"]; x = [q["coef"] for q in rows]; deg = [q["degenerate"] for q in rows]
    i = deg.index(True); hi, lo = x[-1] * 1.08, (x[i] + x[i-1]) / 2
    ax.axvspan(lo, hi, color="#efeeea", lw=0)
    ax.text((lo + hi) / 2, .98, "degenerate\noutput", ha="center", va="top", fontsize=8.5, color="#555555")
    for key, label, color in LINES:
        y = [q[key] for q in rows]; ax.plot(x, y, color=color, lw=2.2, label=label, zorder=3)
        for u, v, b in zip(x, y, deg):
            ax.plot(u, v, "o", ms=7.5, mfc="white" if b else color, mec=color if b else "white", mew=1.8 if b else 1.2, zorder=4)
    ax.set(title=name, xticks=x, xlim=(-.055 * x[-1], hi), ylim=(-.03, 1.04), yticks=[0, .25, .5, .75, 1], xlabel="coefficient $c$")
    ax.tick_params(length=0, labelsize=9.5); ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
axes[0].set_ylabel("rate"); h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper center", frameon=False); fig.tight_layout(rect=(0, 0, 1, .92))
fig.savefig(OUT / "fig_steering_calls.png", dpi=200)
print((OUT / "section5_tables.md").read_text())
