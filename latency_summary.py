#!/usr/bin/env python3
"""
Median / 90th-percentile latency per model from the controlled run. Read-only, no API.
  python3 latency_summary.py --dir ids_bench_latency [--warmup 3]
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="ids_bench_latency")
ap.add_argument("--warmup", type=int, default=3)
a = ap.parse_args()
REASONING = ("qwen3", "deepseek-r1", "gpt-oss", "qwq")


def load(folder):
    out = {}
    for p in sorted(glob.glob(f"{a.dir}/{folder}/results/*__retrieval.jsonl")):
        model = os.path.basename(p).split("__")[0]
        rows = []
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        out[model] = rows
    return out


def stats(rows):
    ok = [r for r in rows if r.get("pred") in (0, 1) and isinstance(r.get("latency"), (int, float))]
    lat = np.array([r["latency"] for r in ok[a.warmup:]], float)
    acc = np.mean([r["pred"] == int(r["truth"]) for r in rows]) if rows else float("nan")
    return dict(flows=len(rows), answered=len(ok), failed=len(rows) - len(ok), n_timed=len(lat),
                median_s=np.median(lat) if len(lat) else np.nan, p90_s=np.percentile(lat, 90) if len(lat) else np.nan,
                mean_s=lat.mean() if len(lat) else np.nan, accuracy=acc)


main = load("main")
if not main:
    raise SystemExit(f"no result files in {a.dir}/main/results yet")
df = pd.DataFrame([dict(model=m, group="reasoning" if m.startswith(REASONING) else "non-reasoning", **stats(r))
                   for m, r in main.items()])
df = df.sort_values(["group", "median_s"])
pd.set_option("display.width", 200)
print("Controlled latency, retrieval mode, 1 worker, same flows for every model (seconds per request)")
print(df.round(2).to_string(index=False))
df.to_csv(f"{a.dir}/latency_controlled.csv", index=False)

pre, post = load("pre"), load("post")
for m in pre:
    if m in post:
        s1, s2 = stats(pre[m]), stats(post[m])
        print(f"\nsentinel {m}: median before {s1['median_s']:.2f}s (n={s1['n_timed']}), after {s2['median_s']:.2f}s (n={s2['n_timed']})"
              f"  -> ratio {s2['median_s'] / s1['median_s']:.2f}" if s1["median_s"] else "")
        print("a ratio far from 1 means the server load changed during the run; read the timings with care")
print(f"\nsaved {a.dir}/latency_controlled.csv")
