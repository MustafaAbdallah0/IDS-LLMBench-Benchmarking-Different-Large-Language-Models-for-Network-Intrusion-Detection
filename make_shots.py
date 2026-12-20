#!/usr/bin/env python3
"""
Build an alternative few-shot example set ("same recipe, new draw") WITHOUT touching the main benchmark.

Recipe (same as bench.py sample): 4 Normal + 1 flow of every attack type, shuffled.
Only the 'shot' rows of splits.csv are replaced; val, test and pool rows stay identical, and the new
examples are drawn from flows that are in none of the four splits (so there is no overlap with the test set).

  python make_shots.py --seed 1 --splits data/splits.csv --data data/IDS2025.csv --out abl_s1/data/splits.csv

Reads two files, writes one new file. No API calls.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

LABEL_COL = "newLabel"

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, help="draw number, e.g. 1, 2, 3 (the original set used the sample seed 42)")
ap.add_argument("--splits", default="data/splits.csv")
ap.add_argument("--data", default="data/IDS2025.csv")
ap.add_argument("--out", required=True, help="where to write the new splits.csv (must not be the original)")
a = ap.parse_args()
if os.path.abspath(a.out) == os.path.abspath(a.splits):
    sys.exit("--out must be a different file from --splits")

df = pd.read_csv(a.data)
df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
df["idx"] = np.arange(len(df))
df["binary"] = (df[LABEL_COL] != "Normal").astype(int)
sp = pd.read_csv(a.splits)
used = set(sp.idx)
rest = df[~df.idx.isin(used)]
rs = 1000 + a.seed
parts = [rest[rest.binary == 0].sample(4, random_state=rs)]
for c in sorted(rest[rest.binary == 1][LABEL_COL].unique()):
    parts.append(rest[rest[LABEL_COL] == c].sample(1, random_state=rs))
shots = pd.concat(parts).sample(frac=1, random_state=rs + 1)
assert not set(shots.idx) & used, "new shots overlap an existing split"

old = sp[sp.split == "shot"]
new = pd.DataFrame({"idx": shots.idx.values, "split": "shot", LABEL_COL: shots[LABEL_COL].values,
                    "binary": shots.binary.values})
out = pd.concat([new, sp[sp.split != "shot"]], ignore_index=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
out.to_csv(a.out, index=False)
same = out[out.split != "shot"].sort_values("idx").reset_index(drop=True)
ref = sp[sp.split != "shot"].sort_values("idx").reset_index(drop=True)
assert same.equals(ref[same.columns]), "non-shot rows changed"
print("original shots:", dict(old[LABEL_COL].value_counts()))
print("new shots     :", dict(new[LABEL_COL].value_counts()))
print("shared flows between old and new shots:", len(set(old.idx) & set(new.idx)))
print(f"wrote {a.out}  (val/test/pool rows identical to the original: {len(same)} rows)")
