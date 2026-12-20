#!/usr/bin/env python3
"""
Does naming the attack families in the system message help the model on a hidden family?
Compares, for the same model, mode, hidden type and flows:
  original system message (results_holdout/)   vs   generic system message (results_holdout_generic/)
Prints recall on the hidden type, false-alarm rate (FPR) on the Normal flows, balanced accuracy,
and a paired exact McNemar test on the common flows. Read-only, no API.

  python3 compare_generic.py [--orig results_holdout] [--generic results_holdout_generic] [--mode fewshot]
"""
import argparse, glob, json, math, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--orig", default="results_holdout")
ap.add_argument("--generic", default="results_holdout_generic")
ap.add_argument("--mode", default="fewshot")
a = ap.parse_args()


def rows(p):
    d = {}
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                d[r["idx"]] = r
    return d


def mcnemar(b, c):                      # exact two-sided
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


out = []
for tdir in sorted(glob.glob(f"{a.generic}/*/splits.csv")):
    t = os.path.basename(os.path.dirname(tdir))
    sp = pd.read_csv(tdir)
    sp = sp[sp.split == "test"]
    att, nor = set(sp[sp.binary == 1].idx), set(sp[sp.binary == 0].idx)
    for pg in glob.glob(f"{a.generic}/{t}/*__{a.mode}.jsonl"):
        m = os.path.basename(pg).split("__")[0]
        g, o = rows(pg), rows(f"{a.orig}/{t}/{m}__{a.mode}.jsonl")
        common = (att | nor) & set(g) & set(o)
        if not common:
            continue

        def stat(d, ids):
            A, N = [i for i in ids if i in att], [i for i in ids if i in nor]
            rec = sum(1 for i in A if d[i].get("pred") == 1) / max(len(A), 1)
            ok = [i for i in N if d[i].get("pred") in (0, 1)]
            fpr = sum(1 for i in ok if d[i]["pred"] == 1) / max(len(ok), 1)
            return rec, fpr, (rec + 1 - fpr) / 2

        ro, fo, bo = stat(o, common)
        rg, fg, bg = stat(g, common)
        okp = lambda d, i: d[i].get("pred") == (1 if i in att else 0)
        b = sum(1 for i in common if okp(g, i) and not okp(o, i))      # generic right, original wrong
        c = sum(1 for i in common if okp(o, i) and not okp(g, i))      # original right, generic wrong
        out.append(dict(model=m, hidden=t, flows=len(common), recall_orig=ro, recall_generic=rg,
                        fpr_orig=fo, fpr_generic=fg, balacc_orig=bo, balacc_generic=bg,
                        generic_only_right=b, orig_only_right=c, p=mcnemar(b, c)))
if not out:
    raise SystemExit("nothing to compare yet (no matching result files in both folders)")
df = pd.DataFrame(out).sort_values(["model", "hidden"])
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(f"mode: {a.mode}  (orig = system message names the families; generic = it does not)")
print(df.round(2).to_string(index=False))
print("\nmean over hidden types:")
print(df.groupby("model")[["recall_orig", "recall_generic", "fpr_orig", "fpr_generic",
                           "balacc_orig", "balacc_generic"]].mean().round(2).to_string())
df.to_csv(f"{a.generic}/compare_generic_{a.mode}.csv", index=False)
print(f"\nsaved {a.generic}/compare_generic_{a.mode}.csv")
