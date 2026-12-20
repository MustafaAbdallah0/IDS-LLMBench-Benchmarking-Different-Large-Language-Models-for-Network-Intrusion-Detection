#!/usr/bin/env python3
"""
qwen3:4b token-cap probe: rerun only the flows that returned no answer, with a larger token limit,
in a scratch copy of the benchmark folder. Your main results are only read, never changed.

  python3 probe_prep.py prep   --src results --dst ../ids_bench_probe/results [--model qwen3_4b]
  (then run bench.py in the scratch folder, see the steps)
  python3 probe_prep.py report --src results --dst ../ids_bench_probe/results [--model qwen3_4b]

prep   : copies each qwen3_4b__MODE.jsonl into the scratch results folder WITHOUT the failed rows, so
         `bench.py run` sees exactly those flows as still to do.
report : how many of the failed flows now have an answer, how many are correct, and the accuracy
         before and after (a flow that still has no answer counts as wrong).
"""
import argparse, json, os
from statistics import median

MODES = ["retrieval", "fewshot", "zeroshot"]
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["prep", "report"])
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--model", default="qwen3_4b")
a = ap.parse_args()
if os.path.abspath(a.src) == os.path.abspath(a.dst):
    raise SystemExit("--dst must be a different folder from --src")


def rows_of(p):
    out = []
    for line in open(p):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def last(rows):
    d = {}
    for r in rows:
        if r.get("split") == "test":
            d[r["idx"]] = r
    return d


ok = lambda r: r.get("pred") in (0, 1)
if a.cmd == "prep":
    os.makedirs(a.dst, exist_ok=True)
    for m in MODES:
        p = os.path.join(a.src, f"{a.model}__{m}.jsonl")
        if not os.path.exists(p):
            print(f"{m}: {p} not found, skipped"); continue
        rows = rows_of(p)
        final = last(rows)
        failed = {i for i, r in final.items() if not ok(r)}
        keep = [r for r in rows if r.get("split") != "test" or (r["idx"] in final and r["idx"] not in failed)]
        with open(os.path.join(a.dst, os.path.basename(p)), "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"{m}: {len(final)} test flows, {len(failed)} failed -> {len(failed)} to rerun")
else:
    tot = [0, 0, 0]
    for m in MODES:
        ps, pd_ = (os.path.join(d, f"{a.model}__{m}.jsonl") for d in (a.src, a.dst))
        if not (os.path.exists(ps) and os.path.exists(pd_)):
            continue
        old, new = last(rows_of(ps)), last(rows_of(pd_))
        failed = [i for i, r in old.items() if not ok(r)]
        if not failed:
            print(f"{m}: no failed flows"); continue
        got = [i for i in failed if i in new and ok(new[i])]
        right = [i for i in got if new[i]["pred"] == int(new[i]["truth"])]
        lat = [new[i]["latency"] for i in got if isinstance(new[i].get("latency"), (int, float))]
        n = len(old)
        acc_old = sum(1 for r in old.values() if ok(r) and r["pred"] == int(r["truth"])) / n
        acc_new = (sum(1 for i, r in old.items() if ok(r) and r["pred"] == int(r["truth"])) + len(right)) / n
        print(f"{m}: {len(failed)} failed flows; with the larger limit {len(got)} now have an answer "
              f"({len(right)} correct), {len(failed) - len(got)} still none"
              + (f"; median latency of recovered flows {median(lat):.0f} s" if lat else ""))
        print(f"   accuracy on {n} flows: {acc_old:.3f} -> {acc_new:.3f}")
        tot[0] += len(failed); tot[1] += len(got); tot[2] += len(right)
    if tot[0]:
        print(f"\nall modes: {tot[0]} failed flows, {tot[1]} recovered ({tot[1]/tot[0]:.0%}), {tot[2]} of those correct")
        print("Reading: if most failures are recovered, the token limit caused them; if most stay empty, the API returns empty replies.")
