#!/usr/bin/env python3
"""
Look at individual flows: is a label suspicious? Read-only, no API, no key.
Run it inside a benchmark folder (next to bench.py, with data/IDS2025.csv and data/splits.csv):

  python inspect_flows.py 6677 13929 16117 18253            # Windows: python ...
  python inspect_flows.py 6677 --k 8

For every flow it prints:
  - its label and split;
  - the k nearest labeled flows in the retrieval pool (the same neighbours the retrieval mode saw,
    same features and scaling) with their labels and distances;
  - other flows in the whole dataset whose feature values are IDENTICAL, with their labels
    (identical flows with different labels are strong evidence of label noise);
  - key feature values next to the median of every class in the pool.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import bench                                          # uses the same data loading and feature list
from sklearn.neighbors import NearestNeighbors

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+", type=int)
ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()

L, F = bench.LABEL_COL, bench.FEATURES
df = bench.load_data().set_index("idx", drop=False)
sp = pd.read_csv(bench.SPLITS).set_index("idx")
pool = df.loc[sp[sp.split == "pool"].index]
tf = lambda d: np.log1p(d[F].clip(lower=0).to_numpy(float))
Xp = tf(pool); mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
nn = NearestNeighbors(n_neighbors=a.k).fit((Xp - mu) / sd)
show = [c for c in ["Destination Port", "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytess", "Flow Packetss",
                    "SYN Flag Count", "ACK Flag Count", "RST Flag Count", "PSH Flag Count"] if c in df.columns]
med = pool.groupby(L)[show].median()

for i in a.ids:
    if i not in df.index:
        print(f"idx {i}: not in the dataset\n"); continue
    row = df.loc[i]
    print("=" * 78)
    print(f"flow {i}: label {row[L]}  (binary {int(row.binary)}), split {sp.split.get(i, 'not in any split')}")
    d, ind = nn.kneighbors((tf(df.loc[[i]]) - mu) / sd)
    nb = pool.iloc[ind[0]]
    labs = list(nb[L])
    print(f"nearest {a.k} pool flows (nearest first):")
    for dist, (ix, r) in zip(d[0], nb.iterrows()):
        print(f"   idx {ix:7d}  {r[L]:14s} distance {dist:6.2f}")
    att = sum(1 for x in labs if x != "Normal")
    print(f"   -> {att} attack / {a.k - att} Normal neighbours; the retrieval prompt points to "
          f"{'ATTACK' if att * 2 > a.k else 'BENIGN' if att * 2 < a.k else 'a tie'}; true label is {'ATTACK' if row.binary else 'BENIGN'}")
    same = df[(df[F].values == row[F].to_numpy(float)).all(axis=1) & (df.idx != i)]
    if len(same):
        c = same[L].value_counts().to_dict()
        print(f"identical flows elsewhere in the dataset (all {len(F)} features equal): {len(same)}  labels {c}")
        print("   examples:", ", ".join(f"{ix} ({same.loc[ix, L]}, {sp.split.get(ix, 'unused')})" for ix in list(same.index)[:6]))
    else:
        print("identical flows elsewhere in the dataset: none")
    print("key features  (this flow | median of each class in the pool):")
    cls = list(med.index)
    print(f"   {'feature':30s} {'this flow':>12s} " + " ".join(f"{c[:11]:>12s}" for c in cls))
    for c in show:
        print(f"   {c:30s} {row[c]:12.4g} " + " ".join(f"{med.loc[k, c]:12.4g}" for k in cls))
    print()
