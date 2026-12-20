#!/usr/bin/env python3
"""
Compare few-shot runs with the original example set against runs with an alternative set.
Reads result files only (no API calls).

  python compare_shots.py results ids_bench_abl_s1\\results [more result folders for the original runs ...]
  python compare_shots.py --orig results results_linux --new ids_bench_abl_s1\\results

For every model that has a *__fewshot.jsonl in the new folder: accuracy, F1, FPR and recall on the
test flows both runs answered, the paired exact McNemar test (failed requests count as wrong), and
recall per attack type, original vs new.
"""
import argparse, glob, json, os
from fractions import Fraction
from math import comb

ap = argparse.ArgumentParser()
ap.add_argument("--orig", nargs="+", required=True, help="folders with the original *__fewshot.jsonl files")
ap.add_argument("--new", required=True, help="folder with the alternative-example runs")
a = ap.parse_args()


def read(p):
    rows = {}
    for line in open(p):
        line = line.strip()
        if line:
            r = json.loads(line)
            if r.get("split") == "test":
                rows[r["idx"]] = r
    return rows


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(Fraction(1), Fraction(2 * sum(comb(n, i) for i in range(k + 1)), 2 ** n)))


def pred(r):
    t = int(r["truth"])
    return r["pred"] if r.get("pred") in (0, 1) else 1 - t        # a failure counts as wrong


def metrics(rows, ids):
    tp = fp = tn = fn = 0
    for i in ids:
        t, p = int(rows[i]["truth"]), pred(rows[i])
        tp += t == 1 and p == 1; fp += t == 0 and p == 1; tn += t == 0 and p == 0; fn += t == 1 and p == 0
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(acc=(tp + tn) / n, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                fpr=fp / (fp + tn) if fp + tn else 0.0, rec=rec, n=n)


out = []
for p in sorted(glob.glob(os.path.join(a.new, "*__fewshot.jsonl"))):
    name = os.path.basename(p)
    orig = None
    for d in a.orig:
        q = os.path.join(d, name)
        if os.path.exists(q):
            orig = read(q); break
    if orig is None:
        print(f"{name}: no original file found, skipped"); continue
    new = read(p)
    ids = sorted(set(orig) & set(new))
    if len(ids) < 100:
        print(f"{name}: only {len(ids)} common flows, skipped"); continue
    mo, mn = metrics(orig, ids), metrics(new, ids)
    b = sum(1 for i in ids if pred(new[i]) == int(new[i]["truth"]) and pred(orig[i]) != int(orig[i]["truth"]))
    c = sum(1 for i in ids if pred(new[i]) != int(new[i]["truth"]) and pred(orig[i]) == int(orig[i]["truth"]))
    print(f"\n=== {name.split('__')[0]}  ({len(ids)} flows"
          + (f", new run is partial: {len(ids)} of the original's {len(orig)}" if len(ids) < len(orig) else "") + ") ===")
    print(f"{'':10s} {'acc':>6s} {'F1':>6s} {'FPR':>6s} {'recall':>7s}")
    print(f"{'original':10s} {mo['acc']:6.3f} {mo['f1']:6.3f} {mo['fpr']:6.3f} {mo['rec']:7.3f}")
    print(f"{'new draw':10s} {mn['acc']:6.3f} {mn['f1']:6.3f} {mn['fpr']:6.3f} {mn['rec']:7.3f}")
    print(f"change in accuracy {mn['acc']-mo['acc']:+.3f}; new right/original wrong b={b}, new wrong/original right c={c}, "
          f"exact McNemar p={mcnemar(b, c):.4f}")
    types = sorted({orig[i].get("type") for i in ids if int(orig[i]["truth"]) == 1})
    line = []
    for t in types:
        ti = [i for i in ids if orig[i].get("type") == t]
        ho = sum(pred(orig[i]) == 1 for i in ti); hn = sum(pred(new[i]) == 1 for i in ti)
        line.append(f"{t} {ho}->{hn}/{len(ti)}")
    print("attacks caught, original->new: " + "; ".join(line))
    out.append((name.split("__")[0], mo, mn, b, c))
if out:
    print("\nsummary (accuracy original -> new, FPR original -> new):")
    for m, mo, mn, b, c in out:
        print(f"  {m:34s} {mo['acc']:.3f} -> {mn['acc']:.3f}   FPR {mo['fpr']:.3f} -> {mn['fpr']:.3f}   p={mcnemar(b, c):.4f}")
