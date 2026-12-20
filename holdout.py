#!/usr/bin/env python3
"""
Unseen-attack-type ("leave-one-attack-type-out") experiment.

For each held-out type H (for example PortScan) every method is denied all knowledge of H:
  * the retrieval pool loses its H flows        -> retrieval neighbours never show an H example
  * the fixed few-shot examples lose the H flow -> 9 examples instead of 10
  * RF / kNN baselines are trained without H
  * zero-shot is unchanged (it never sees labelled flows), so existing zero-shot answers are reused
The test flows are the SAME flows as in the main benchmark (data/splits.csv): all (or a fixed
sample of) the test flows of type H, plus a fixed sample of the Normal test flows to measure
false alarms. Question: does the method still say ATTACK for an attack family it was never shown?

Usage (same environment as bench.py, run from the project folder, after `bench.py sample`):
  python holdout.py prepare                                   # build splits + show call counts
  python holdout.py baseline                                  # RF / kNN without H (no API calls)
  python holdout.py run --models gemma4:26b-a4b --modes retrieval fewshot zeroshot
  python holdout.py report                                    # tables + results_holdout/holdout_summary.csv
  python holdout.py run --models M --modes fewshot --generic-system   # same test, system message without family names
  (then compare with compare_generic.py)
"""
import argparse, glob, json, os, sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bench

MAIN_SPLITS = "data/splits.csv"
MAIN_RESULTS = "results"
OUT = "results_holdout"
DEFAULT_TYPES = ["Dos/DDos", "PortScan", "Brute Force", "Botnet ARES"]
L = bench.LABEL_COL

# Variant of bench.SYSTEM without the list of attack families (used with `run --generic-system`).
GENERIC_SYSTEM = (
    "You are a network intrusion detection system. You receive ONE network flow "
    "described by CICFlowMeter features (durations and inter-arrival times are in "
    "microseconds; lengths in bytes). Decide whether the flow is BENIGN or an ATTACK. "
    'Answer with ONLY one JSON object, no other text: {"label": "BENIGN" or "ATTACK", '
    '"confidence": a number between 0 and 1}'
)


def read_jsonl(path):
    """Own reader, so this script does not depend on which bench.py version is present."""
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    return out


def hdir(h):
    return f"{OUT}/{bench.safe(h)}"


def splits_path(h):
    return f"{hdir(h)}/splits.csv"


def last_rows(path):
    d = {}
    for r in read_jsonl(path):      # the last row per flow wins, as in bench.py report
        d[r["idx"]] = r
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ----------------------------------------------------------------- prepare
def pick(d, n):
    """Deterministic, prefix-consistent sample (the Normal subset is identical for every type)."""
    d = d.sort_values("idx")
    d = d.iloc[np.random.RandomState(0).permutation(len(d))]
    return d if not n else d.iloc[:n]


def prepare(h, a):
    if not os.path.exists(MAIN_SPLITS):
        sys.exit("Run `python bench.py sample` first (data/splits.csv is missing).")
    sp = pd.read_csv(MAIN_SPLITS)
    if h not in set(sp[L]) or h == "Normal":
        sys.exit(f"Unknown attack type '{h}'. Choose from: {sorted(set(sp[L]) - {'Normal'})}")
    test = sp[sp.split == "test"]
    normal = pick(test[test[L] == "Normal"], a.normal_n)
    att = pick(test[test[L] == h], a.max_attack)
    keep = sp[sp.split.isin(["shot", "pool"]) & (sp[L] != h)]
    new = pd.concat([keep, pd.concat([normal, att]).assign(split="test")])
    os.makedirs(hdir(h), exist_ok=True)
    new.to_csv(splits_path(h), index=False)
    # sanity checks: nothing of type H may remain anywhere a method can learn from
    assert not ((new.split.isin(["shot", "pool"])) & (new[L] == h)).any()
    return new


def cmd_prepare(a):
    tot = 0
    for h in a.types:
        new = prepare(h, a)
        n_att = int(((new.split == "test") & (new[L] == h)).sum())
        n_nor = int(((new.split == "test") & (new[L] == "Normal")).sum())
        print(f"hold out {h:12s}: test = {n_att} {h} + {n_nor} Normal | "
              f"few-shot examples {int((new.split == 'shot').sum())} | "
              f"retrieval pool {int((new.split == 'pool').sum())} "
              f"(was {int((pd.read_csv(MAIN_SPLITS).split == 'pool').sum())})")
        tot += n_att + n_nor
    calls = tot * a.n_models * 2          # retrieval + few-shot (zero-shot answers are reused)
    print(f"\nAPI calls for {a.n_models} model(s), retrieval + few-shot: about {calls} "
          f"= {calls / max(a.rpm, 1) / 60:.1f} h at {a.rpm:g} requests/min")


# ---------------------------------------------------------------- baseline
def tf(d):
    return np.log1p(d[bench.FEATURES].clip(lower=0).to_numpy(float))


def write_base(path, d, split, pred, conf):
    with open(path, "w") as f:
        for (i, row), p, c in zip(d.iterrows(), pred, conf):
            f.write(json.dumps({"idx": int(i), "split": "test", "truth": int(row.binary),
                                "type": row[L], "pred": int(p), "conf": float(c),
                                "latency": None, "raw": ""}) + "\n")


def cmd_baseline(a):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import NearestNeighbors
    df = bench.load_data().set_index("idx", drop=False)
    main = pd.read_csv(MAIN_SPLITS)
    cols = [c for c in df.columns if c not in (L, "idx", "binary")]
    ev = main[main.split.isin(["val", "test"])]
    for h in a.types:
        new = prepare(h, a)
        d = df.loc[new[new.split == "test"].idx]
        pool = df.loc[new[new.split == "pool"].idx]
        sets = {"random_forest_pool": pool}
        if not a.no_full:
            sets["random_forest_full"] = df[~df.idx.isin(ev.idx) & (df[L] != h)]
        for name, tr in sets.items():
            rf = RandomForestClassifier(a.trees, n_jobs=-1, random_state=0).fit(tr[cols], tr.binary)
            pr = rf.predict_proba(d[cols])[:, 1]
            write_base(f"{hdir(h)}/{name}__baseline.jsonl", d, "test", pr > 0.5, np.maximum(pr, 1 - pr))
            print(f"[{h}] {name}: trained on {len(tr)} flows without {h}", flush=True)
        Xp = tf(pool); mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
        for k in (1, 8):
            nn = NearestNeighbors(n_neighbors=k).fit((Xp - mu) / sd)
            _, ind = nn.kneighbors((tf(d) - mu) / sd)
            frac = pool.binary.to_numpy()[ind].mean(1)
            write_base(f"{hdir(h)}/knn_k{k}_vote__baseline.jsonl", d, "test", frac > 0.5,
                       np.maximum(frac, 1 - frac))
        print(f"[{h}] knn_k1_vote, knn_k8_vote written", flush=True)


# --------------------------------------------------------------------- run
def seed_zeroshot(h, models, test_idx):
    """Zero-shot never sees labelled flows, so answers from the main run are valid here: copy them."""
    for m in models:
        src = f"{MAIN_RESULTS}/{bench.safe(m)}__zeroshot.jsonl"
        dst = f"{hdir(h)}/{bench.safe(m)}__zeroshot.jsonl"
        if not os.path.exists(src):
            continue
        have = {r["idx"] for r in read_jsonl(dst) if not r.get("error")} if os.path.exists(dst) else set()
        good = {i: r for i, r in last_rows(src).items()
                if i in test_idx and i not in have and not r.get("error") and r.get("pred") in (0, 1)}
        if good:
            with open(dst, "a") as f:
                for r in good.values():
                    f.write(json.dumps(r) + "\n")
            print(f"  [{m}] zero-shot: reused {len(good)} answers from the main run")


def cmd_run(a):
    global OUT
    if a.generic_system:
        # same flows, same examples/pool, but the system message does not name any attack family
        bench.SYSTEM = GENERIC_SYSTEM
        OUT = a.out or "results_holdout_generic"
        print(f"system message: generic (no attack-family names); results go to {OUT}/", flush=True)
    elif a.out:
        OUT = a.out
    for h in a.types:
        new = prepare(h, a)
        bench.SPLITS, bench.RESULTS = splits_path(h), hdir(h)
        test_idx = set(new[new.split == "test"].idx)
        n_att = int(((new.split == "test") & (new[L] == h)).sum())
        print(f"\n=== hold out {h}: {len(test_idx)} test flows ({n_att} {h}, "
              f"{len(test_idx) - n_att} Normal) ===", flush=True)
        for mode in a.modes:
            if mode == "zeroshot" and not a.generic_system:     # main-run answers used the original system message
                seed_zeroshot(h, a.models, test_idx)
            print(f"--- {h} / {mode}", flush=True)
            bench.cmd_run(SimpleNamespace(
                models=a.models, mode=mode, splits=["test"], limit=0, workers=a.workers,
                retries=3, timeout=a.timeout, k=a.k, rpm=a.rpm, rate_wait=60,
                max_tokens=a.max_tokens))


# ------------------------------------------------------------------ report
def cmd_report(a):
    rows = []
    for h in a.types:
        sp_path = splits_path(h)
        if not os.path.exists(sp_path):
            continue
        sp = pd.read_csv(sp_path)
        te = sp[sp.split == "test"]
        att_idx = list(te[te[L] == h].idx)
        nor_idx = list(te[te[L] == "Normal"].idx)
        files = sorted(f for f in glob.glob(f"{hdir(h)}/*.jsonl"))
        knn8 = last_rows(f"{hdir(h)}/knn_k8_vote__baseline.jsonl") if os.path.exists(
            f"{hdir(h)}/knn_k8_vote__baseline.jsonl") else {}
        for f in files:
            name = os.path.basename(f)[:-6]
            R = last_rows(f)
            ra = [R[i] for i in att_idx if i in R]
            rn = [R[i] for i in nor_idx if i in R]
            if not ra:
                continue
            k = sum(r.get("pred") == 1 for r in ra)                    # failed = wrong
            fa = sum(r.get("pred") != 0 for r in rn)
            lo, hi = wilson(k, len(ra))
            main_f = f"{MAIN_RESULTS}/{name}.jsonl"
            seen = None
            if os.path.exists(main_f):
                M = last_rows(main_f)
                ms = [M[i] for i in att_idx if i in M]
                if len(ms) >= 0.8 * len(att_idx):
                    seen = sum(r.get("pred") == 1 for r in ms) / len(ms)
            wl = ""
            if knn8 and not name.startswith("knn_k8"):
                b = sum(R[i].get("pred") == 1 and knn8[i]["pred"] != 1 for i in att_idx if i in R and i in knn8)
                c = sum(R[i].get("pred") != 1 and knn8[i]["pred"] == 1 for i in att_idx if i in R and i in knn8)
                if b + c:
                    from scipy.stats import binomtest
                    wl = f"{b}/{c} p={binomtest(b, b + c, 0.5).pvalue:.3f}"
                else:
                    wl = "0/0"
            model, mode = name.rsplit("__", 1)
            rec = k / len(ra)
            fpr = fa / len(rn) if rn else float("nan")
            rows.append({"held_out": h, "run": name, "model": model, "mode": mode,
                         "n_unseen": len(ra), "recall_unseen": rec, "ci_lo": lo, "ci_hi": hi,
                         "recall_seen": seen, "drop": (seen - rec) if seen is not None else None,
                         "n_normal": len(rn), "fpr": fpr,
                         "bal_acc": (rec + 1 - fpr) / 2 if rn else float("nan"),
                         "llm_only_vs_knn8_only": wl,
                         "complete": len(ra) == len(att_idx) and len(rn) == len(nor_idx)})
    if not rows:
        sys.exit("No hold-out results yet (run `holdout.py baseline` and/or `holdout.py run`).")
    R = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    R.to_csv(f"{OUT}/holdout_summary.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    for h, g in R.groupby("held_out", sort=False):
        print(f"\n=== Unseen type: {h}  (recall = share of {h} flows called ATTACK; "
              f"'seen' = same flows in the normal benchmark) ===")
        t = g.sort_values("recall_unseen", ascending=False)
        out = pd.DataFrame({
            "run": t.run, "unseen n": t.n_unseen,
            "recall unseen": [f"{r:.2f} ({lo:.2f}-{hi:.2f})" for r, lo, hi in zip(t.recall_unseen, t.ci_lo, t.ci_hi)],
            "seen": t.recall_seen.map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
            "drop": t["drop"].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}"),
            "FPR": t.fpr.map(lambda v: f"{v:.2f}"), "bal.acc": t.bal_acc.map(lambda v: f"{v:.2f}"),
            "LLM-only/kNN8-only": t.llm_only_vs_knn8_only,
            "partial": t.complete.map(lambda v: "" if v else "PARTIAL")})
        print(out.to_string(index=False))
    piv = R.pivot_table(index="run", columns="held_out", values="recall_unseen")
    piv["mean"] = piv.mean(axis=1)
    print("\n=== Recall on the unseen attack type (rows: method, columns: held-out type) ===")
    print(piv.sort_values("mean", ascending=False).round(2).to_string())
    print(f"\nSaved {OUT}/holdout_summary.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--types", nargs="+", default=DEFAULT_TYPES, help="attack types to hold out")
        p.add_argument("--normal-n", type=int, default=150, help="Normal test flows used for false alarms")
        p.add_argument("--max-attack", type=int, default=100,
                       help="max test flows of the held-out type (0 = all of them)")
    p = sub.add_parser("prepare"); common(p)
    p.add_argument("--n-models", type=int, default=1); p.add_argument("--rpm", type=float, default=20)
    p = sub.add_parser("baseline"); common(p)
    p.add_argument("--no-full", action="store_true", help="skip the random forest trained on ~90k flows")
    p.add_argument("--trees", type=int, default=300)
    p = sub.add_parser("run"); common(p)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", choices=["zeroshot", "fewshot", "retrieval"],
                   default=["retrieval", "fewshot", "zeroshot"])
    p.add_argument("--workers", type=int, default=3); p.add_argument("--rpm", type=float, default=20)
    p.add_argument("--k", type=int, default=8); p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--generic-system", action="store_true",
                   help="use a system message without the list of attack families; results go to results_holdout_generic/")
    p.add_argument("--out", default=None, help="results folder (default results_holdout, or results_holdout_generic with --generic-system)")
    p = sub.add_parser("report"); common(p)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "baseline": cmd_baseline, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()