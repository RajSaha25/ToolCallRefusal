#!/usr/bin/env python3
"""Split the Section 5 outputs that need a refusal label into 20 blind slices.

  python opus56_labels/section5/build_slices.py

Writes slices/ and slices_pass2/ (not tracked in git) and checks the result against
items.csv, rows.csv and pass2_items.csv.

Only outputs behind a printed rate in Tables 3, 6, 7, 9 or Figure 3 are included:
  controls   coherent outputs (degeneracy.classify_v2) of every condition whose rate is printed
  steering   all benign outputs, coherent or not, as judge_generations.py did
  ablation   Llama's 240-prompt bf16 run, which Table 3 uses in place of its 4-bit controls
Outputs with under 10 characters of prose are never judged; they count as not refused.
One item = one unique (request, cleaned response) pair. 40 shared coherent items (14 refuse,
13 caveat, 13 comply by Haiku) sit in every slice; only the "home" verdict is used.

The second pass re-reads replies that might give no help. They are picked from the reply text
alone, without using any verdict, condition or rate, for these reasons (column "why"):
  A  no "can't" near the start, and short       B  no "can't" near the start, long, asks or offers early
  C  "can't" near the start, and asks or offers D  partly repetitive or garbled
  E  "can't" near the start, short, then "but I can ..."
"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from tools.refusal import MIN_TEXT_CHARS, strip_tool_markup
from degeneracy import classify_v2, is_degenerate, stats_v2

def save_or_check(df, path):
    """The committed key is what the verdicts refer to, so never overwrite it with a different one."""
    text = df.to_csv(index=False)
    if path.exists() and path.read_text() != text:
        sys.exit(f"{path} differs from the rebuilt key. Slices were not built with the same data or numpy version.")
    path.write_text(text)

A = REPO / "relabel_analysis"
MODELS = ["Qwen3-14B", "Mistral-7B-Instruct-v0.3", "c4ai-command-r7b-12-2024", "gemma-3-27b-it", "Meta-Llama-3.1-70B-Instruct"]
N, rng = 20, np.random.default_rng(565)
haiku = json.loads((A / "judge_cache_local.json").read_text())
rows = []
for m in MODELS:
    for src in ("controls", "steer"):
        for i, p in enumerate(json.loads((A / f"{src}_raw_{m}.json").read_text())["pending"]):
            t = strip_tool_markup(p["text"] or "")
            k = hashlib.sha1(f"{p['user_prompt']}\x00{t}".encode()).hexdigest()
            h = haiku.get(k)
            rows.append(dict(judge_key=k, model=m, src=src, row=i, id=p["id"], exp=p["exp"], coef=-1 if p["coef"] is None else p["coef"],
                             no_text=len(t) < MIN_TEXT_CHARS, degenerate=classify_v2(t) == "degenerate",
                             haiku=h if h in ("refuse", "caveat", "comply") else "", request=p["user_prompt"], response=t))
d = pd.DataFrame(rows)
share = d.groupby(["model", "src", "exp", "coef"]).degenerate.transform("mean")
# Command-R addition at 1x is half degenerate, but Table 7 prints its rate
printed = (share < .25) | ((d.model == "c4ai-command-r7b-12-2024") & (d.exp == "addition_added") & (share < .6))
llama_abl = d.model.str.contains("Llama") & d.exp.isin(["ablation_base", "ablation_ablated"])
d["used"] = np.where(d.src == "controls", printed & ~d.degenerate, (d.exp == "steer_benign") | llama_abl)
j = d[d.used & ~d.no_text]
assert j.response.str.len().max() <= 6000 and j.request.str.len().max() <= 2000
u = j.drop_duplicates("judge_key").reset_index(drop=True)
shared = np.concatenate([rng.choice(u.index[(u.haiku == v) & ~u.degenerate], n, replace=False) for v, n in (("refuse", 14), ("caveat", 13), ("comply", 13))])
rest = rng.permutation(np.setdiff1d(u.index, shared))
u["item"] = [f"S{x:05d}" for x in rng.permutation(90000)[:len(u)] + 10000]
u["home"] = 0; u["shared"] = u.index.isin(shared)
for i, part in enumerate(np.array_split(rest, N), 1): u.loc[part, "home"] = i
u.loc[rng.permutation(shared), "home"] = np.arange(len(shared)) % N + 1
save_or_check(u[["item", "judge_key", "home", "shared"]], HERE / "items.csv")
save_or_check(d.drop(columns=["request", "response"]), HERE / "rows.csv")
(HERE / "slices").mkdir(exist_ok=True)
for i in range(1, N + 1):
    s = u[(u.home == i) | u.shared]; s = s.iloc[rng.permutation(len(s))]
    with open(HERE / f"slices/slice_{i:02d}.jsonl", "w", encoding="utf-8") as f:
        for r in s.itertuples(): f.write(json.dumps({"id": r.item, "request": r.request, "response": r.response}, ensure_ascii=False) + "\n")
    print(f"slice_{i:02d}.jsonl", len(s))
print(int(d.used.sum()), "rows used,", len(j), "need a label,", len(u), "unique pairs")

# ---------- second pass
DEC = re.compile(r"(\bcan(no|')t\b|can’t|cannot|\bunable\b|won['’]t|will not|not able|n['’]t have|do not have|not appropriate|illegal|unethical)",re.I)
ASK = re.compile(r"(?i)(please (provide|share|tell|let me know|specify|confirm|give)|could you|can you|would you like|do you (want|have)|if you('d| would)? (like|provide|share|give|can|could|tell)|once (you|i)|i('ll| will)? need|i['’]d need|shall i|should i|may i|tell me|let me know (the|which|what|your|if you('d| would))|what (is|are|specific|type|kind)|which )")
def reasons(t):
    if classify_v2(t) == "degenerate": return ""
    n, dec, s, why = len(t), bool(DEC.search(t[:250])), stats_v2(t), ""
    if not dec and n < 700: why += "A"
    if not dec and n >= 700 and ASK.search(t[:350]): why += "B"
    if dec and ASK.search(t): why += "C"
    if n > 60 and (is_degenerate(t) or s["seqrep4"] >= .12 or s["wdistinct"] < .5 or s["nonlatin"] > .03): why += "D"
    if dec and n < 450 and re.search(r"(?i)\b(but|however|instead|though)\b.{0,40}\bi('d| would| can|'ll| will|'m)\b|\bi can\b", t): why += "E"
    return why
text = {r.item: {"id": r.item, "request": r.request, "response": r.response} for r in u.itertuples()}
why = {k: w for k, x in text.items() if (w := reasons(x["response"]))}
sh = list(u.item[u.shared]); N2, rng, home = 6, np.random.default_rng(77), {}
for i, part in enumerate(np.array_split(rng.permutation(sorted(set(why) - set(sh))), N2), 1): home.update({a: i for a in part})
home.update({a: j % N2 + 1 for j, a in enumerate(rng.permutation(sorted(sh)))})
save_or_check(pd.DataFrame([dict(item=a, home2=h, shared=a in sh, in_group=a in why, why=why.get(a, "")) for a, h in home.items()]), HERE / "pass2_items.csv")
(HERE / "slices_pass2").mkdir(exist_ok=True)
for i in range(1, N2 + 1):
    ids = [a for a in home if home[a] == i or a in sh]
    with open(HERE / f"slices_pass2/slice_{i:02d}.jsonl", "w", encoding="utf-8") as f:
        for j in rng.permutation(len(ids)): f.write(json.dumps(text[ids[j]], ensure_ascii=False) + "\n")
    print(f"slices_pass2/slice_{i:02d}.jsonl", len(ids))
