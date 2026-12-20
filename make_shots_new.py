#!/usr/bin/env python3
"""
Build an alternative few-shot example set ("same recipe, new draw") WITHOUT touching the main benchmark.

Recipe (same as bench.py sample): 4 Normal + 1 flow of every attack type, shuffled.
Only the 'shot' rows of splits.csv are replaced; val, test and pool rows stay identical, and the new
examples are drawn from flows that are in none of the four splits (so there is no overlap with the test set).

  python make_shots.py --seed 1 --out abl_s1/data/splits.csv                                   # arm A: new draw of the 10 examples
  python make_shots.py --mode add --add-normal 4 --seed 1 --out abl_b/data/splits.csv          # arm B: original 10 + 4 more Normal (14 shots)
  python make_shots.py --mode add --add-brute-force 2 --seed 1 --out abl_c/data/splits.csv     # arm C: original 10 + 2 more Brute Force (12 shots)
  (add mode keeps the original 10 examples and appends the extra ones, then shuffles; options can be combined)

Reads two files, writes one new file. No API calls.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

LABEL_COL = "newLabel"

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, help="draw number, e.g. 1, 2, 3 (the original set used the sample seed 42)")
ap.add_argument("--mode", choices=["redraw", "add"], default="redraw",
                help="redraw = 4 Normal + 1 per attack type, new random examples (default); add = keep the original examples and add more")
ap.add_argument("--add-normal", type=int, default=0, help="(add mode) extra Normal examples")
ap.add_argument("--add-brute-force", type=int, default=0, help="(add mode) extra Brute Force examples")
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
old = sp[sp.split == "shot"]
if a.mode == "redraw":
    parts = [rest[rest.binary == 0].sample(4, random_state=rs)]
    for c in sorted(rest[rest.binary == 1][LABEL_COL].unique()):
        parts.append(rest[rest[LABEL_COL] == c].sample(1, random_state=rs))
    shots = pd.concat(parts).sample(frac=1, random_state=rs + 1)
else:
    if a.add_normal <= 0 and a.add_brute_force <= 0:
        sys.exit("add mode needs --add-normal and/or --add-brute-force")
    parts = [df[df.idx.isin(old.idx)]]
    if a.add_normal:
        parts.append(rest[rest.binary == 0].sample(a.add_normal, random_state=rs))
    if a.add_brute_force:
        parts.append(rest[rest[LABEL_COL] == "Brute Force"].sample(a.add_brute_force, random_state=rs))
    shots = pd.concat(parts).sample(frac=1, random_state=rs + 1)
assert not (set(shots.idx) - set(old.idx)) & used, "new shots overlap an existing split"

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
print("shots:", len(new), "(Normal %d, attack %d); shared flows with the original shots: %d" % ((new.binary == 0).sum(), (new.binary == 1).sum(), len(set(old.idx) & set(new.idx))))
print(f"wrote {a.out}  (val/test/pool rows identical to the original: {len(same)} rows)")
