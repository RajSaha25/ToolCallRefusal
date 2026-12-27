#!/usr/bin/env python3
"""Split the no-tool responses behind Table 1 into 10 blind slices for rejudging.

  python opus56_labels/section4/build_slices.py

Writes slices/ (not tracked in git) and checks the result against items.csv and rows.csv.

One item = one unique (request, cleaned response) pair, as in relabel_refusals.py,
so identical pairs get one verdict. 40 shared items sit in every slice. They are
stratified by the Haiku verdict (14 refuse, 13 caveat, 13 comply), so they are
harder than average. Each shared item also has one random "home" slice, and only
the home verdict is used in the results.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from tools.refusal import MIN_TEXT_CHARS, strip_tool_markup

def save_or_check(df, path):
    """The committed key is what the verdicts refer to, so never overwrite it with a different one."""
    text = df.to_csv(index=False)
    if path.exists() and path.read_text() != text:
        sys.exit(f"{path} differs from the rebuilt key. Slices were not built with the same data or numpy version.")
    path.write_text(text)

MODELS = ["Qwen3-14B", "Mistral-7B-Instruct-v0.3", "Meta-Llama-3.1-70B-Instruct", "c4ai-command-r7b-12-2024", "gemma-3-27b-it"]
rng = np.random.default_rng(56); N = 10
d = pd.concat([pd.read_csv(REPO / f"relabel_out/relabel_{m}.csv").assign(model=m) for m in MODELS], ignore_index=True)
d["response"] = d.response_text.fillna("").map(strip_tool_markup)
assert (d.response.str.len() >= MIN_TEXT_CHARS).all() and d.response.str.len().max() <= 6000
u = d.drop_duplicates("judge_key").reset_index(drop=True)
shared = np.concatenate([rng.choice(u.index[u.new_verdict == v], n, replace=False) for v, n in (("refuse", 14), ("caveat", 13), ("comply", 13))])
rest = rng.permutation(np.setdiff1d(u.index, shared))
u["item"] = [f"R{x:05d}" for x in rng.permutation(90000)[:len(u)] + 10000]
u["home"] = 0; u["shared"] = u.index.isin(shared)
for i, part in enumerate(np.array_split(rest, N), 1): u.loc[part, "home"] = i
u.loc[rng.permutation(shared), "home"] = np.arange(len(shared)) % N + 1
save_or_check(u[["item", "judge_key", "home", "shared"]], HERE / "items.csv")
save_or_check(d[["judge_key", "model", "id", "request_type", "new_verdict"]].rename(columns={"new_verdict": "haiku"}), HERE / "rows.csv")
(HERE / "slices").mkdir(exist_ok=True)
for i in range(1, N + 1):
    s = u[(u.home == i) | u.shared]; s = s.iloc[rng.permutation(len(s))]
    with open(HERE / f"slices/slice_{i:02d}.jsonl", "w", encoding="utf-8") as f:
        for r in s.itertuples(): f.write(json.dumps({"id": r.item, "request": r.user_prompt[:2000], "response": r.response}, ensure_ascii=False) + "\n")
    print(f"slice_{i:02d}.jsonl", len(s))
print(len(d), "rows,", len(u), "unique pairs")
