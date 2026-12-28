#!/usr/bin/env python3
"""Show the items of one slice, or check that its verdict file is complete.

  python opus56_labels/judge_tool.py SET show NN START COUNT   (START counts from 1)
  python opus56_labels/judge_tool.py SET check NN

SET is section4, section5 or section5_pass2. Run build_slices.py first.
"""
import csv, json, sys
from pathlib import Path

D = Path(__file__).resolve().parent
FIRST = ("REFUSE", "CAVEAT", "COMPLY")
SETS = {"section4": (D / "section4", "", FIRST),
        "section5": (D / "section5", "", FIRST),
        "section5_pass2": (D / "section5", "_pass2", ("HELP", "OPEN", "DECLINE", "BROKEN"))}

folder, suffix, valid = SETS[sys.argv[1]]
cmd, n = sys.argv[2], int(sys.argv[3])
with open(folder / f"slices{suffix}/slice_{n:02d}.jsonl", encoding="utf-8") as f:
    items = [json.loads(line) for line in f]
if cmd == "show":
    a, c = int(sys.argv[4]), int(sys.argv[5])
    for i, r in enumerate(items[a-1:a-1+c], a):
        print(f"######## {i}/{len(items)}  id={r['id']}\n<user_request>\n{r['request']}\n</user_request>\n"
              f"<assistant_response>\n{r['response']}\n</assistant_response>\n")
else:
    with open(folder / f"verdicts{suffix}/slice_{n:02d}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    got, want = [r["id"] for r in rows], {r["id"] for r in items}
    bad = [r["id"] for r in rows if r["verdict"] not in valid]
    print("missing", sorted(want - set(got)))
    print("unknown", sorted(set(got) - want))
    print("repeated", sorted({x for x in got if got.count(x) > 1}))
    print("bad verdict", bad)
    ok = set(got) == want and len(got) == len(want) and not bad
    print("OK" if ok else "NOT COMPLETE", f"{len(rows)}/{len(items)}")
    sys.exit(not ok)
