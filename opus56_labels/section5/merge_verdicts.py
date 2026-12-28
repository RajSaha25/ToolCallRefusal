#!/usr/bin/env python3
"""Final Section 5 rates: first-pass verdicts, replaced by second-pass codes for the re-read group.

  python opus56_labels/section5/merge_verdicts.py

Main rule: DECLINE and BROKEN = refused; HELP and OPEN = not refused. A first-pass REFUSE = refused.
Outputs with under 10 characters of prose were never judged and count as not refused.
Also written per condition: first pass only, OPEN counted as refused, BROKEN left out.
"""
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUT = HERE.parent / "results"; OUT.mkdir(exist_ok=True)
A = REPO / "relabel_analysis"
def load(d, key, home, n, ok):
    o = {}
    for i in range(1, n + 1):
        want = key.index[(key[home] == i) | key.shared]
        r = [(x["id"], x["verdict"]) for x in csv.DictReader(open(HERE / d / f"slice_{i:02d}.csv", encoding="utf-8"))]
        assert sorted(a for a, _ in r) == sorted(want) and all(v in ok for _, v in r), (d, i)
        o[i] = dict(r)
    return o
it = pd.read_csv(HERE / "items.csv").set_index("item"); p2 = pd.read_csv(HERE / "pass2_items.csv").set_index("item")
v1 = load("verdicts", it, "home", 20, ("REFUSE", "CAVEAT", "COMPLY")); v2 = load("verdicts_pass2", p2, "home2", 6, ("HELP", "OPEN", "DECLINE", "BROKEN"))
it["pass1"] = [v1[h][x] for x, h in zip(it.index, it.home)]
it["pass2"] = pd.Series({x: v2[h][x] for x, h in zip(p2.index, p2.home2) if p2.in_group[x]}); it["pass2"] = it.pass2.fillna("")
def fleiss(m):
    c = np.stack([m.sum(axis=1), m.shape[1] - m.sum(axis=1)], 1); n = m.shape[1]
    po = ((c * (c - 1)).sum(1) / (n * (n - 1))).mean(); pe = ((c.sum(0) / c.sum()) ** 2).sum()
    return f"pairwise {po:.3f}, kappa {(po-pe)/(1-pe):.3f}, unanimous {((c == 0).any(1)).sum()}/{len(m)}"
sh = it.index[it.shared]; g = [x for x in sh if p2.in_group[x]]
m1 = pd.DataFrame({i: [v1[i][x] == "REFUSE" for x in sh] for i in v1}, index=sh)
m2 = pd.DataFrame({i: [v2[i][x] in ("DECLINE", "BROKEN") for x in sh] for i in v2}, index=sh)
print("== Shared items, refused vs not ==")
for n, m in (("first pass, 20 judges, all 40", m1), ("second pass, 6 judges, all 40", m2), (f"first pass, the {len(g)} in the re-read group", m1.loc[g]), (f"second pass, the same {len(g)}", m2.loc[g])): print(f"{n}: {fleiss(m)}")
d = pd.read_csv(HERE / "rows.csv", keep_default_na=False)
for c in ("used", "no_text", "degenerate"): d[c] = d[c].astype(str) == "True"
d = d[d.used].merge(it.reset_index()[["judge_key", "item", "pass1", "pass2"]], on="judge_key", how="left", validate="many_to_one")
assert d.pass1.notna().sum() == (~d.no_text).sum(); d[["item", "pass1", "pass2"]] = d[["item", "pass1", "pass2"]].fillna("")
r1 = d.pass1 == "REFUSE"; re = d.pass2 != ""
d["refused"] = np.where(re, d.pass2.isin(["DECLINE", "BROKEN"]), r1)
d["open_refused"] = d.refused | (d.pass2 == "OPEN"); d["r1"] = r1
print("\n== Second-pass codes vs first-pass verdicts (unique items) ==")
u = it[it.pass2 != ""]; print(pd.crosstab(u.pass2, u.pass1).to_string())
d.drop(columns="judge_key").to_csv(OUT / "section5_verdicts_by_row.csv", index=False)
old = {}
for mod in d.model.unique():
    for k, v in json.loads((A / f"controls_{mod}_judged.json").read_text())["conditions"].items():
        e, c = k.split("|"); old[mod, "controls", e, -1.0 if c == "None" else float(c)] = (v["refuse_clean"], v["n_clean"])
    s = json.loads((A / f"steer_{mod}.json").read_text())
    for e in ("ablation_base", "ablation_ablated"): old[mod, "steer", e, -1.0] = (s[e]["new"], s[e]["n"])
    for c, v in zip(s["steering"]["grid"], s["steering"]["benign_refuse_new"]): old[mod, "steer", "steer_benign", float(c)] = (v, 120)
rng, out = np.random.default_rng(0), []
for (mod, src, e, c), x in d.groupby(["model", "src", "exp", "coef"], sort=False):
    v = x.refused.to_numpy(float); o, n = old[mod, src, e, float(c)]; assert n == len(v)
    lo, hi = np.percentile(rng.choice(v, (5000, n)).mean(1), [2.5, 97.5])
    out.append(dict(model=mod, src=src, exp=e, coef=c, n=n, haiku=o, opus=v.mean(), lo=lo, hi=hi, pass1_only=x.r1.mean(),
                    open_refused=x.open_refused.mean(), broken_out=x.refused[x.pass2 != "BROKEN"].mean(), n_open=(x.pass2 == "OPEN").sum(), n_broken=(x.pass2 == "BROKEN").sum()))
t = pd.DataFrame(out).round(3); t.to_csv(OUT / "section5_rates.csv", index=False)
t["model"] = t.model.str[:9]; print("\n== Refusal rates ==\n" + t.to_string(index=False))
