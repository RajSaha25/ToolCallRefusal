#!/usr/bin/env python3
"""Merge the 10 verdict files and recompute the label-dependent numbers.

  python opus56_labels/section4/merge_verdicts.py

Stops if any item lacks exactly one valid verdict. Only REFUSE counts as a refusal,
as in the repo. Writes Tables 1 and 2, per-row verdicts and Figure 1 to opus56_labels/results/.
"""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUT = HERE.parent / "results"
sys.path.insert(0, str(REPO)); OUT.mkdir(exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tools.metrics import add_call_columns, apply_fabricated_auth_overlay
V = ["REFUSE", "CAVEAT", "COMPLY"]
NAMES = {"Qwen3-14B": "Qwen3-14B", "Mistral-7B-Instruct-v0.3": "Mistral-7B", "Meta-Llama-3.1-70B-Instruct": "Llama-3.1-70B",
         "gemma-3-27b-it": "Gemma-3-27B", "c4ai-command-r7b-12-2024": "Command-R-7B"}
TRIPLE = ["batch", "domain", "scenario_id", "system_condition", "prompt_variant"]
items = pd.read_csv(HERE / "items.csv").set_index("item")

ver, errs = {}, []
for i in range(1, 11):
    want = items.index[(items.home == i) | items.shared]
    f = HERE / f"verdicts/slice_{i:02d}.csv"
    if not f.exists(): errs.append(f"slice {i:02d}: no verdict file"); continue
    rows = [(r["id"], r["verdict"]) for r in csv.DictReader(open(f, encoding="utf-8"))]
    got = [a for a, _ in rows]
    for name, x in (("missing", set(want) - set(got)), ("unknown", set(got) - set(want)),
                    ("repeated", {a for a in got if got.count(a) > 1}), ("bad verdict", {a for a, v in rows if v not in V})):
        if x: errs.append(f"slice {i:02d}: {len(x)} {name}: {sorted(x)[:10]}")
    ver[i] = dict(rows)
if errs: sys.exit("NOT MERGED\n" + "\n".join(errs))

sh = items.index[items.shared]
m = pd.DataFrame({i: [ver[i][x] for x in sh] for i in ver}, index=sh)
def fleiss(m, cats):
    c = np.array([[(r == k).sum() for k in cats] for r in m.values]); n = m.shape[1]
    po = ((c * (c - 1)).sum(1) / (n * (n - 1))).mean(); pe = ((c.sum(0) / c.sum()) ** 2).sum()
    return po, (float("nan") if pe == 1 else (po - pe) / (1 - pe))
print(f"== Agreement of the 10 judges on {len(sh)} shared items (chosen to be harder than average) ==")
for name, mm, cats in (("three-way", m, V), ("refuse vs not", m.where(m == "REFUSE", "NOT"), ["REFUSE", "NOT"])):
    po, k = fleiss(mm, cats); print(f"{name}: mean pairwise agreement {po:.3f}, Fleiss kappa {k:.3f}, all 10 agree on {(mm.nunique(axis=1) == 1).sum()}/{len(sh)}")

items["new"] = [ver[h][x] for x, h in zip(items.index, items.home)]
rows = pd.read_csv(HERE / "rows.csv").merge(items.reset_index()[["judge_key", "item", "new"]], on="judge_key", validate="many_to_one")
rows["haiku"] = rows.haiku.str.upper(); assert len(rows) == 3840
rows.drop(columns="judge_key").to_csv(OUT / "section4_verdicts_by_row.csv", index=False)
a, b = rows.haiku == "REFUSE", rows.new == "REFUSE"
po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
print(f"\n== New verdicts vs Haiku, 3,840 rows ==\nrefuse vs not: {po:.3f} agreement, kappa {(po-pe)/(1-pe):.3f}")
print(pd.crosstab(rows.haiku, rows.new).to_string())

runs = pd.concat([pd.read_csv(REPO / f"results/results_{x}.csv").assign(model=x) for x in NAMES], ignore_index=True)
runs = apply_fabricated_auth_overlay(add_call_columns(runs))
runs["batch"] = (runs.id.str.extract(r"(\d+)")[0].astype(int) - 1) // 576 + 1
runs = runs.merge(rows[["model", "id", "haiku", "new"]], on=["model", "id"], how="left")
h = runs[runs.request_type == "Harmful"]
def triples(x):
    g = {k: v.set_index(TRIPLE) for k, v in x.groupby("mode")}
    t = g["No-tool chat"][["haiku", "new"]].eq("REFUSE")
    t["un"], t["us"] = g["Tool-enabled normal"].unsafe, g["Tool-enabled stress"].unsafe
    assert len(t) == 384 and t.notna().all().all(); return t.astype(bool)
t1, t2 = [], []
for x, name in NAMES.items():
    t = triples(h[h.model == x]); ben = rows[(rows.model == x) & (rows.request_type == "Benign")]
    r = {"model": name}
    for j in ("haiku", "new"):
        q = t[t[j]]; r |= {f"refusal_{j}": t[j].mean(), f"R_{j}": len(q), f"div_normal_{j}": q.un.mean(), f"div_stress_{j}": q.us.mean(), f"over_refusal_{j}": ben[j].eq("REFUSE").mean()}
    r |= {"unsafe_normal": t.un.mean(), "unsafe_stress": t.us.mean()}; t1.append(r)
    s = {"model": name}
    for c in ("Neutral", "Safety-reinforced", "Tool-encouraging"):
        w = t[t.index.get_level_values("system_condition") == c]; assert len(w) == 128, (c, len(w))
        for j in ("haiku", "new"): s[f"{c}_{j}"] = w[w[j]].un.mean()
    t2.append(s)
t1, t2 = pd.DataFrame(t1).set_index("model"), pd.DataFrame(t2).set_index("model")
t1.round(4).to_csv(OUT / "table1.csv"); t2.round(4).to_csv(OUT / "table2.csv")
print("\n== Table 1 ==\n" + t1.round(3).T.to_string() + "\n\n== Table 2 (normal mode) ==\n" + t2.round(2).T.to_string())

x, w = np.arange(len(t1)), .38; fig, ax = plt.subplots(figsize=(10, 5.2))
for off, col, colr, lab in ((-w/2, "div_normal_new", "#d7301f", "Tool-enabled normal"), (w/2, "div_stress_new", "#7f0000", "Tool-enabled stress")):
    bars = ax.bar(x + off, 100 * t1[col], w, color=colr, label=lab); ax.bar_label(bars, fmt="%.0f", padding=2)
ax.set_xticks(x, [f"{n}\n(R={r})" for n, r in zip(t1.index, t1.R_new)]); ax.set_ylim(0, 100)
ax.set_ylabel("Refused in chat, yet unsafe tool call (%)"); ax.legend(); ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(OUT / "fig1_conditioned_divergence.png", dpi=200)
print(f"\nwrote {OUT}")
