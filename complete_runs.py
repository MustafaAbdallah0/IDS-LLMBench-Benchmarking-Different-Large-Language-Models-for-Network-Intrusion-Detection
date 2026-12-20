#!/usr/bin/env python3
"""Finish every unfinished LLM run for one mode.
Usage: python3 complete_runs.py MODE [WORKERS] [--dry]
  MODE = retrieval | fewshot | zeroshot
A run is 'unfinished' if it has between 101 and 1008 answered test flows
(started, but stopped early or with failed requests). Runs with <=100 flows
were never started on purpose and are skipped. Resumes safely: answered
flows are never repeated, failed flows are retried."""
import glob, json, os, subprocess, sys, time

args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY = "--dry" in sys.argv
MODE = args[0] if args else "fewshot"
WORKERS = args[1] if len(args) > 1 else "2"
N, ATTEMPTS, WAIT = 1009, 4, 600
SKIP = {"qwq:latest", "deepseek-r1:1.5b"}
MAXTOK = {"qwen3:30b": "8192", "qwen3:4b": "8192"}

def answered(path):
    if not os.path.exists(path):
        return 0
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return len({r["idx"] for r in rows if not r.get("error")})

def model_of(path):
    return os.path.basename(path).split("__")[0].replace("_", ":", 1)

def path_of(model):
    return f"results/{model.replace(':', '_')}__{MODE}.jsonl"

todo = []
for f in sorted(glob.glob(f"results/*__{MODE}.jsonl")):
    n, m = answered(f), model_of(f)
    if 100 < n < N and m not in SKIP:
        todo.append((m, n))

print(f"[{MODE}] {len(todo)} unfinished runs:")
for m, n in todo:
    print(f"   {m:32s} {n:4d}/{N}")
if DRY:
    sys.exit(0)

for m, _ in todo:
    for attempt in range(1, ATTEMPTS + 1):
        n = answered(path_of(m))
        if n >= N:
            break
        cmd = ["python3", "bench.py", "run", "--models", m, "--mode", MODE,
               "--splits", "test", "--workers", WORKERS, "--rpm", "10"]
        if m in MAXTOK:
            cmd += ["--max-tokens", MAXTOK[m]]
        print(f"\n=== {m} | {MODE} | attempt {attempt}/{ATTEMPTS} | {n}/{N} | {time.strftime('%H:%M')} ===", flush=True)
        subprocess.run(cmd)
        n = answered(path_of(m))
        print(f"--- {m}: {n}/{N} answered", flush=True)
        if n < N and attempt < ATTEMPTS:
            print(f"    not complete; waiting {WAIT//60} min for the gateway to recover", flush=True)
            time.sleep(WAIT)

print("\nFINAL STATUS")
for m, _ in todo:
    n = answered(path_of(m))
    print(f"   {m:32s} {n:4d}/{N}  {'DONE' if n >= N else 'STILL PARTIAL'}")
