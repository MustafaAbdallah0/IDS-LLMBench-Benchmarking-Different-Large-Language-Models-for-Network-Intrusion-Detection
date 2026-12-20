#!/usr/bin/env python3
"""
Make a COPY of your bench.py that can also retry flows whose earlier answer was empty or unparseable.
The original file is never modified.

  python patch_retry_empty.py bench.py bench_retry.py

New option on the copy:   python bench_retry.py run ... --retry-empty
Without --retry-empty the copy behaves exactly like the original (only error rows are retried).
A retried flow is appended to the results file; `report` keeps the last row per flow, so the new answer replaces the empty one.
"""
import py_compile, sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
src, dst = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "bench_retry.py")
if dst == src:
    sys.exit("choose a different output name than the input")
s = open(src).read()
VARIANTS = [
    # (original text, replacement)
    ('done = {r["idx"] for r in read_jsonl(path) if not r.get("error")}',
     'done = {r["idx"] for r in read_jsonl(path)\n'
     '                    if not r.get("error") and not (a.retry_empty and r.get("pred") is None)}'),
    ('done = {r["idx"] for r in map(json.loads, (l for l in f if l.strip()))\n'
     '                        if not r.get("error")}',
     'done = {r["idx"] for r in map(json.loads, (l for l in f if l.strip()))\n'
     '                        if not r.get("error") and not (a.retry_empty and r.get("pred") is None)}'),
]
a2 = 'r.add_argument("--max-tokens", type=int, default=0)'
b2 = a2 + '; r.add_argument("--retry-empty", action="store_true", help="also retry flows whose earlier answer was empty or unparseable (default: only errors are retried)")'
hit = [v for v in VARIANTS if s.count(v[0]) == 1]
if len(hit) != 1 or s.count(a2) != 1:
    sys.exit("this bench.py has a different 'done = ...' block than the two versions I know. Send me: sed -n 270,285p bench.py")
out = s.replace(hit[0][0], hit[0][1]).replace(a2, b2)
open(dst, "w").write(out)
py_compile.compile(dst, doraise=True)
print(f"wrote {dst} (syntax checked). Use it like bench.py, plus --retry-empty.")