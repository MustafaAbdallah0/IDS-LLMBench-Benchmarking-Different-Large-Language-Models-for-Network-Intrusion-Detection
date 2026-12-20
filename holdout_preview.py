#!/usr/bin/env python3
"""
Preview of the unseen-attack-type test with NO API calls. Read-only.

For each held-out type H it takes the same test flows as holdout.py (results_holdout/<H>/splits.csv,
made by `holdout.py prepare`) and reads the answers already in your main result files:
  zero-shot : never sees examples, so its recall on H is the same whether H is hidden or not
  retrieval / few-shot (type VISIBLE, from the main run): the reference the hidden-type run will be compared with
plus the RF / kNN baselines with H hidden (from results_holdout, made by `holdout.py baseline`).

  python3 holdout_preview.py --results results [results_linux ...] [--holdout results_holdout]

recall = share of the H attack flows called ATTACK (a failed request counts as a miss).
FPR    = share of the Normal flows called ATTACK (failed requests are left out).
"""
import argparse, glob, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", nargs="+", default=["results"])
ap.add_argument("--holdout", default="results_holdout")
ap.add_argument("--min-models", type=int, default=1)
a = ap.parse_args()


def rows(p):
    out = {}
    for line in open(p):
        line = line.strip()
        if line:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("split", "test") == "test":
                out[r["idx"]] = r            # last row per flow wins
    return out


runs = {}                                    # (model, mode) -> {idx: row}
for d in a.results:
    for p in glob.glob(os.path.join(d, "*__*.jsonl")):
        name = os.path.basename(p)[:-6]
        m, mode = name.rsplit("__", 1)
        if mode in ("zeroshot", "fewshot", "retrieval"):
            cur = runs.setdefault((m, mode), {})
            cur.update(rows(p))

types = sorted(d for d in os.listdir(a.holdout) if os.path.exists(f"{a.holdout}/{d}/splits.csv"))
if not types:
    raise SystemExit(f"no {a.holdout}/<type>/splits.csv found: run `python3 holdout.py prepare` first")
info = {}
for t in types:
    sp = pd.read_csv(f"{a.holdout}/{t}/splits.csv")
    sp = sp[sp.split == "test"]
    att = set(sp[sp.binary == 1].idx)
    nor = set(sp[sp.binary == 0].idx)
    info[t] = (att, nor)


def score(d, att, nor):
    if not d or not att <= set(d) or len(nor & set(d)) == 0:
        return None
    rec = sum(1 for i in att if d[i].get("pred") == 1) / len(att)
    ok = [i for i in nor if i in d and d[i].get("pred") in (0, 1)]
    fpr = sum(1 for i in ok if d[i]["pred"] == 1) / len(ok) if ok else float("nan")
    return rec, fpr


tab = []
for (m, mode), d in sorted(runs.items()):
    for t in types:
        att, nor = info[t]
        s = score(d, att, nor)
        if s:
            tab.append(dict(model=m, mode=mode, held_out=t, recall=s[0], fpr=s[1]))
for t in types:                                   # baselines with the type hidden
    att, nor = info[t]
    for p in glob.glob(f"{a.holdout}/{t}/*__baseline.jsonl"):
        s = score(rows(p), att, nor)
        if s:
            tab.append(dict(model=os.path.basename(p).split("__")[0], mode="baseline (type hidden)", held_out=t,
                            recall=s[0], fpr=s[1]))
df = pd.DataFrame(tab)
if df.empty:
    raise SystemExit("nothing to show (no matching result rows for the held-out test flows)")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

print("Recall on the held-out attack type  (zero-shot = same with the type hidden; retrieval/few-shot = type visible, main run)")
for mode in ["zeroshot", "retrieval", "fewshot", "baseline (type hidden)"]:
    sub = df[df["mode"] == mode]
    if sub.empty:
        continue
    pv = sub.pivot(index="model", columns="held_out", values="recall")
    pv["mean"] = pv.mean(axis=1)
    print(f"\n== {mode} ==")
    print(pv.sort_values("mean", ascending=False).round(2).to_string())
f = df[df["mode"] == "zeroshot"]
if not f.empty:
    print("\nzero-shot false-alarm rate on the Normal flows of the same test sets (mean over types):")
    print(f.groupby("model").fpr.mean().sort_values().round(2).to_string())
df.to_csv(f"{a.holdout}/holdout_preview.csv", index=False)
print(f"\nsaved {a.holdout}/holdout_preview.csv")
