#!/usr/bin/env python3
"""Per-attack-type recall for every result file of one mode.
Usage (inside ids_bench_clean):  python3 per_type_recall.py [MODE] [--csv out.csv]
  MODE = retrieval (default) | fewshot | zeroshot
Reads results/*__MODE.jsonl. Failed requests count as misses.
Only files with 1009 attempted flows are shown unless --all is given."""
import glob, json, os, sys, csv, collections

args = [a for a in sys.argv[1:] if not a.startswith("--")]
MODE = args[0] if args else "retrieval"
ALL = "--all" in sys.argv
out = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
TYPES = ["PortScan", "Dos/DDos", "Brute Force", "Web Attack", "Botnet ARES", "Infiltration"]

def model_of(p):
    return os.path.basename(p).split("__")[0].replace("_", ":", 1)

table = []
for f in sorted(glob.glob(f"results/*__{MODE}.jsonl")):
    last = {}
    for l in open(f):
        if l.strip():
            r = json.loads(l); last[r["idx"]] = r
    R = list(last.values())
    if len(R) < 1009 and not ALL:
        continue
    hit, tot = collections.Counter(), collections.Counter()
    nh = nt = 0
    for r in R:
        if r["truth"] == 1:
            tot[r["type"]] += 1
            ok = (not r.get("error")) and r.get("pred") == 1
            hit[r["type"]] += ok
        else:
            nt += 1
            nh += (not r.get("error")) and r.get("pred") == 1
    allatt = sum(tot.values())
    row = {"model": model_of(f), "n": len(R),
           "recall": sum(hit.values()) / allatt if allatt else float("nan"),
           "far": nh / nt if nt else float("nan")}
    for t in TYPES:
        row[t] = f"{hit[t]}/{tot[t]}" if tot[t] else "-"
    table.append(row)

table.sort(key=lambda r: -r["recall"])
hdr = ["model", "n", "recall", "far"] + TYPES
print(f"{'model':32s} {'n':>5s} {'recall':>6s} {'FAR':>5s}  " + "  ".join(f"{t[:9]:>9s}" for t in TYPES))
for r in table:
    print(f"{r['model']:32s} {r['n']:5d} {r['recall']:6.3f} {r['far']:5.3f}  " + "  ".join(f"{r[t]:>9s}" for t in TYPES))
if out:
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr); w.writeheader(); w.writerows(table)
    print("wrote", out)
