#!/usr/bin/env python3
"""
Inspect the 10 few-shot examples of each draw (original, seed 1, seed 2). Read-only: no API, no key.
Run it in the Windows benchmark folder (next to bench.py, with data/IDS2025.csv or IDS2025.xlsx):

  python inspect_shots.py
  python inspect_shots.py --draw original=data/splits.csv --draw seed1=..\\ids_bench_abl_s1\\data\\splits.csv --draw seed2=..\\ids_bench_abl_s2\\data\\splits.csv

Per draw it prints:
  A. the 10 examples with key feature values, and how TYPICAL each one is for its class
     (percentile of its distance to the class median among the pool flows of that class; high = unusual)
     and which class median it is closest to (a DoS/DDoS example closest to the Normal median is a red flag);
  B. a model-free proxy for what the examples teach: every TEST flow is assigned the label of its nearest example
     (same log1p + standardized features as the retrieval mode). This is NOT what an LLM does, but if it
     collapses on DoS/DDoS for one draw, the examples are a plausible reason;
  C. which example the missed DoS/DDoS test flows are nearest to, and which attack example the false-alarm Normal
     test flows are nearest to.
Then it prints the observed LLM DoS/DDoS catches (from claude/fewshot_example_draw_ablation.md) for comparison.
Output is also saved to shots_inspection.txt.
"""
import argparse, io, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import bench

L, F = bench.LABEL_COL, bench.FEATURES
ap = argparse.ArgumentParser()
ap.add_argument("--draw", action="append", default=[], help="NAME=path/to/splits.csv (repeat). Default: the three draws")
ap.add_argument("--out", default="shots_inspection.txt")
a = ap.parse_args()
draws = [d.split("=", 1) for d in a.draw] or [
    ["original", os.path.join("data", "splits.csv")],
    ["seed1", os.path.join("..", "ids_bench_abl_s1", "data", "splits.csv")],
    ["seed2", os.path.join("..", "ids_bench_abl_s2", "data", "splits.csv")],
]
for n, p in draws:
    if not os.path.exists(p):
        sys.exit(f"splits file for '{n}' not found: {p}  (check the path, or pass --draw {n}=<path>)")

buf = io.StringIO()


def out(s=""):
    print(s)
    buf.write(s + "\n")


df = bench.load_data().set_index("idx", drop=False)
ref = pd.read_csv(draws[0][1])
pool = df.loc[ref[ref.split == "pool"].idx]
test = df.loc[ref[ref.split == "test"].idx]
for n, p in draws[1:]:
    s2 = pd.read_csv(p)
    assert set(s2[s2.split == "test"].idx) == set(test.idx), f"{n}: test split differs from the original"
    assert set(s2[s2.split == "pool"].idx) == set(pool.idx), f"{n}: pool split differs from the original"


def tf(d):
    return np.log1p(d[F].clip(lower=0).to_numpy(float))


Xp = tf(pool)
mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
z = lambda d: (tf(d) - mu) / sd
Zp, Zt = z(pool), z(test)
classes = sorted(pool[L].unique())
cmed = {c: np.median(Zp[(pool[L] == c).to_numpy()], axis=0) for c in classes}
cdist = {c: np.linalg.norm(Zp[(pool[L] == c).to_numpy()] - cmed[c], axis=1) for c in classes}
show = [c for c in ["Destination Port", "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Packetss",
                    "SYN Flag Count", "ACK Flag Count", "PSH Flag Count", "RST Flag Count"] if c in df.columns]
short = {"Destination Port": "port", "Protocol": "proto", "Flow Duration": "dur_us", "Total Fwd Packets": "fwdP",
         "Total Backward Packets": "bwdP", "Total Length of Fwd Packets": "fwdB", "Total Length of Bwd Packets": "bwdB",
         "Flow Packetss": "pkt/s", "SYN Flag Count": "SYN", "ACK Flag Count": "ACK", "PSH Flag Count": "PSH",
         "RST Flag Count": "RST"}
med = pool.groupby(L)[show].median()

out(f"pool {len(pool)} flows, test {len(test)} flows; classes: {', '.join(classes)}")
out("test counts: " + ", ".join(f"{c} {n}" for c, n in test[L].value_counts().items()))
out("\nClass medians in the pool (for reference):")
out(med.rename(columns=short).round(1).to_string())

summary = []
ids_by_draw = {}
for name, path in draws:
    sp = pd.read_csv(path)
    shots = df.loc[sp[sp.split == "shot"].idx]
    ids_by_draw[name] = set(shots.idx)
    assert not (set(shots.idx) & set(test.idx)), f"{name}: an example is also a test flow"
    Zs = z(shots)
    out("\n" + "=" * 100)
    out(f"DRAW {name}   ({path})   {len(shots)} examples: " + ", ".join(f"{k} {v}" for k, v in shots[L].value_counts().items()))
    out("=" * 100)
    out("A. examples (typical% = percentile of its distance to its class median among pool flows of that class; "
        "closest = class whose median it is nearest to)")
    rows = []
    for i, (ix, r) in enumerate(shots.iterrows()):
        c = r[L]
        d_own = np.linalg.norm(Zs[i] - cmed[c])
        pct = 100 * (cdist[c] < d_own).mean()
        near = min(classes, key=lambda k: np.linalg.norm(Zs[i] - cmed[k]))
        rows.append({"idx": ix, "label": c, "typical%": round(pct), "closest": near + ("  <-- not own class" if near != c else ""),
                     **{short[k]: r[k] for k in show}})
    out(pd.DataFrame(rows).to_string(index=False))

    out("\nB. proxy: label of the nearest example, for every test flow (this is NOT an LLM; it shows what the examples cover)")
    D = np.linalg.norm(Zt[:, None, :] - Zs[None, :, :], axis=2)
    nn = D.argmin(1)
    pred_attack = (shots.binary.to_numpy()[nn] == 1)
    truth = test.binary.to_numpy() == 1
    res = []
    for c in classes:
        m = (test[L] == c).to_numpy()
        if c == "Normal":
            res.append((c, int(m.sum()), f"false alarms {int(pred_attack[m].sum())} ({pred_attack[m].mean():.3f})"))
        else:
            res.append((c, int(m.sum()), f"caught {int(pred_attack[m].sum())} ({pred_attack[m].mean():.3f})"))
    for c, n, s in res:
        out(f"   {c:14s} n={n:4d}  {s}")
    acc = (pred_attack == truth).mean()
    out(f"   proxy accuracy {acc:.3f}")
    dos = [c for c in classes if c.lower().startswith("dos")]
    dos_c = dos[0] if dos else None
    row = {"draw": name, "proxy_acc": round(acc, 3)}
    for c in classes:
        m = (test[L] == c).to_numpy()
        row[c] = round(float(pred_attack[m].mean()), 3)
    summary.append(row)

    out("\nC. where the mistakes go (nearest example in each case)")
    lab = shots[L].to_numpy(); sid = shots.idx.to_numpy()
    for c in classes:
        m = (test[L] == c).to_numpy()
        wrong = m & (pred_attack != truth)
        if not wrong.any():
            continue
        cnt = pd.Series([f"{sid[j]} ({lab[j]})" for j in nn[wrong]]).value_counts()
        kind = "false alarms" if c == "Normal" else "missed"
        out(f"   {c} {kind} ({int(wrong.sum())}): nearest example -> " + "; ".join(f"{k}: {v}" for k, v in cnt.items()))

out("\n" + "=" * 100)
out("D. summary of the proxy (share of test flows of each class that get an ATTACK label from the nearest example;")
out("   for Normal this is the false-alarm rate, for attacks it is recall)")
out(pd.DataFrame(summary).to_string(index=False))
out("\nExamples shared between draws: " + ", ".join(
    f"{a_}&{b_}: {len(ids_by_draw[a_] & ids_by_draw[b_])}" for i, a_ in enumerate(ids_by_draw) for b_ in list(ids_by_draw)[i + 1:]))
out("\nObserved LLM DoS/DDoS flows caught (of 199), original / seed 1 / seed 2 (from claude/fewshot_example_draw_ablation.md):")
out("   gemma4:26b-a4b 57 / 172 / 66;  llama3.1:70b 144 / 194 / 61;  llama3.3:70b 188 / 196 / 79;  llama4 187 / 191 / 181")
out("Observed LLM false-alarm rates (FPR) original / seed 1 / seed 2:")
out("   gemma4 0.248 / 0.198 / 0.286;  llama3.1 0.310 / 0.468 / 0.250;  llama3.3 0.360 / 0.498 / 0.278;  llama4 0.510 / 0.462 / 0.484;  qwen2.5:72b 0.234 / 0.294 / 0.240")
out("\nReading guide: if the proxy shows low DoS/DDoS recall exactly where the LLMs missed them (seed 2), or the DoS/DDoS example is")
out("atypical (high typical%) or closest to the Normal median, the examples are a plausible cause. If the proxy is flat across draws,")
out("the examples' feature values do not explain the swing and the cause is in how each model reads them (hypothesis, untested).")
with open(a.out, "w", encoding="utf-8") as f:
    f.write(buf.getvalue())
print(f"\nsaved {a.out}")
