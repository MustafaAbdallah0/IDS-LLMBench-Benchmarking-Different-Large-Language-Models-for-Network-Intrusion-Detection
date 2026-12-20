#!/usr/bin/env python3
"""
Extra analyses on the finished IDS benchmark. Reads result files only (no API calls, no key).

  python analyze_extra.py heldout results_win results_linux
  python analyze_extra.py mcnemar results_win results_linux
  python analyze_extra.py mcnemar results_win results_linux --heldout

Give one or more results folders (Windows, Linux, Colab); files are merged by name.
Only runs with at least 1,000 test flows are used. Failed requests count as wrong,
exactly as in `bench.py report`.

heldout : accuracy / F1 / FPR on all 1,009 test flows vs. on the 909 flows that were NOT
          in the 100-flow screen, plus the rank change of every model, per mode.
          The 100 screen flows are read from the runs that stopped at 100 flows
          (override with --screen FILE).
mcnemar : exact McNemar tests (two-sided), Holm-corrected within each family:
          (a) each LLM vs kNN k=1 and vs RF full, per mode
          (b) retrieval vs few-shot vs zero-shot for each LLM (paired, same flows)
          Add --heldout to restrict both to the 909 held-out flows.
Outputs are printed and saved as CSV in the current folder.
"""
import argparse, csv, glob, json, os, sys
from collections import Counter
from fractions import Fraction
from math import comb

MODES = ["retrieval", "fewshot", "zeroshot"]
BASE_KNN, BASE_RF = "knn_k1_vote", "random_forest_full"


def load_runs(dirs):
    """name -> {idx: (truth, pred_or_None)}  (last row per flow wins; test split only)"""
    runs, seen = {}, {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*__*.jsonl"))):
            name = os.path.basename(p)[:-6]
            rows = {}
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if r.get("split") == "test":
                        rows[r["idx"]] = (int(r["truth"]), r.get("pred"))
            if name in runs:
                if rows != runs[name]:
                    print(f"  note: {name} exists in {seen[name]} and {d}; keeping the larger one")
                if len(rows) <= len(runs[name]):
                    continue
            runs[name] = rows
            seen[name] = d
    return runs


def screen_ids(runs, override):
    if override:
        rows = load_runs([os.path.dirname(override) or "."]).get(os.path.basename(override)[:-6])
        if rows is None:
            sys.exit(f"cannot read {override}")
        return set(rows)
    sets = Counter(frozenset(r) for r in runs.values() if len(r) == 100)
    if not sets:
        sys.exit("No 100-flow screen files found. Pass --screen path/to/a_100_flow_result.jsonl")
    ids, n = sets.most_common(1)[0]
    total = sum(sets.values())
    print(f"100-flow screen: {n} of {total} screen files share the same 100 flows")
    if n < total:
        print("  warning: some screen files use a different set of 100 flows")
    return set(ids)


def usable(runs):
    return {k: v for k, v in runs.items() if len(v) >= 1000}


def correct_vec(run, ids):
    """1 if the model's answer was right, 0 if wrong or failed."""
    return {i: int(run[i][1] in (0, 1) and run[i][1] == run[i][0]) for i in ids}


def metrics(run, ids):
    tp = fp = tn = fn = 0
    for i in ids:
        t, p = run[i]
        if p not in (0, 1):
            p = 1 - t                      # failure counts as wrong
        if t == 1 and p == 1: tp += 1
        elif t == 0 and p == 1: fp += 1
        elif t == 0 and p == 0: tn += 1
        else: fn += 1
    n = tp + fp + tn + fn
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(n=n, acc=acc, prec=prec, rec=rec, f1=f1, fpr=fpr)


def ranks(values):
    order = sorted(values, key=lambda k: -values[k])
    return {k: i + 1 for i, k in enumerate(order)}


def spearman(r1, r2):
    ks = list(r1)
    n = len(ks)
    if n < 3:
        return float("nan")
    d2 = sum((r1[k] - r2[k]) ** 2 for k in ks)
    return 1 - 6 * d2 / (n * (n * n - 1))


def cmd_heldout(runs, args):
    ok = usable(runs)
    screen = screen_ids(runs, args.screen)
    allids = None
    for r in ok.values():
        allids = set(r) if allids is None else allids & set(r)
    if not screen <= allids:
        print(f"  warning: {len(screen - allids)} screen flows are not in the common test set")
    held = sorted(allids - screen)
    allids = sorted(allids)
    lab = {i: next(iter(ok.values()))[i][0] for i in allids}
    share = lambda ids: sum(lab[i] for i in ids) / len(ids)
    print(f"test flows {len(allids)} (attack share {share(allids):.3f}); held-out {len(held)} "
          f"(attack share {share(held):.3f}); screen {len(screen)}")
    print("note: attack share differs, so accuracy and FPR can shift a little for that reason alone\n")
    out = []
    for mode in MODES:
        names = [n for n in ok if n.endswith("__" + mode)]
        if not names:
            continue
        m_all = {n: metrics(ok[n], allids) for n in names}
        m_held = {n: metrics(ok[n], held) for n in names}
        r_all = ranks({n: m_all[n]["acc"] for n in names})
        r_held = ranks({n: m_held[n]["acc"] for n in names})
        print(f"=== {mode} ===")
        print(f"{'model':36s} {'acc1009':>8s} {'acc909':>8s} {'delta':>7s} {'F1_1009':>8s} {'F1_909':>7s} "
              f"{'FPR1009':>8s} {'FPR909':>7s} {'rank':>10s}")
        for n in sorted(names, key=lambda k: r_all[k]):
            a, h = m_all[n], m_held[n]
            model = n.split("__")[0]
            print(f"{model:36s} {a['acc']:8.3f} {h['acc']:8.3f} {h['acc']-a['acc']:+7.3f} {a['f1']:8.3f} "
                  f"{h['f1']:7.3f} {a['fpr']:8.3f} {h['fpr']:7.3f} {r_all[n]:>4d} -> {r_held[n]:<3d}")
            out.append([mode, model, a["acc"], h["acc"], h["acc"] - a["acc"], a["prec"], h["prec"],
                        a["rec"], h["rec"], a["f1"], h["f1"], a["fpr"], h["fpr"], r_all[n], r_held[n]])
        d = [abs(m_held[n]["acc"] - m_all[n]["acc"]) for n in names]
        shift = max(abs(r_all[n] - r_held[n]) for n in names)
        print(f"  mean |delta acc| {sum(d)/len(d):.3f}, max {max(d):.3f}; Spearman rank correlation "
              f"{spearman(r_all, r_held):.3f}; largest rank move {shift}\n")
    with open("heldout_909.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "model", "acc_1009", "acc_909", "delta_acc", "prec_1009", "prec_909",
                    "rec_1009", "rec_909", "f1_1009", "f1_909", "fpr_1009", "fpr_909",
                    "rank_1009", "rank_909"])
        w.writerows(out)
    print("saved heldout_909.csv")


def mcnemar_exact(b, c):
    """two-sided exact McNemar = binomial test of b vs c with p = 0.5"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running, m = [0.0] * len(pvals), 0.0, len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def compare(ca, cb, ids):
    b = sum(1 for i in ids if ca[i] == 1 and cb[i] == 0)    # A right, B wrong
    c = sum(1 for i in ids if ca[i] == 0 and cb[i] == 1)    # A wrong, B right
    return b, c, mcnemar_exact(b, c)


def cmd_mcnemar(runs, args):
    ok = usable(runs)
    allids = None
    for r in ok.values():
        allids = set(r) if allids is None else allids & set(r)
    if args.heldout:
        allids = allids - screen_ids(runs, args.screen)
        print(f"restricted to the {len(allids)} held-out flows\n")
    ids = sorted(allids)
    corr = {n: correct_vec(r, ids) for n, r in ok.items()}
    rows = []

    print("=== (a) LLM vs baselines, per mode (A = LLM; b = LLM right & baseline wrong, c = reverse) ===")
    for mode in MODES:
        for base in (BASE_KNN, BASE_RF):
            bn = base + "__baseline"
            if bn not in corr:
                print(f"  (no {bn} file found; skipping)")
                continue
            names = sorted(n for n in corr if n.endswith("__" + mode))
            res = [compare(corr[n], corr[bn], ids) for n in names]
            adj = holm([r[2] for r in res])
            print(f"\n[{mode}] vs {base}")
            print(f"{'model':36s} {'b':>4s} {'c':>4s} {'p':>9s} {'p_holm':>9s}  verdict")
            for n, (b, c, p), pa in zip(names, res, adj):
                verdict = ("LLM better" if b > c else "baseline better" if c > b else "tie") if pa < 0.05 else "no significant difference"
                print(f"{n.split('__')[0]:36s} {b:4d} {c:4d} {p:9.4f} {pa:9.4f}  {verdict}")
                rows.append(["vs_baseline", mode, n.split("__")[0], base, b, c, p, pa, verdict])

    print("\n=== (b) mode vs mode for the same model (A = first mode) ===")
    pairs = [("fewshot", "zeroshot"), ("retrieval", "fewshot"), ("retrieval", "zeroshot")]
    models = sorted({n.split("__")[0] for n in corr if not n.endswith("__baseline")})
    for ma, mb in pairs:
        names = [m for m in models if f"{m}__{ma}" in corr and f"{m}__{mb}" in corr]
        res = [compare(corr[f"{m}__{ma}"], corr[f"{m}__{mb}"], ids) for m in names]
        adj = holm([r[2] for r in res])
        print(f"\n{ma} vs {mb}")
        print(f"{'model':36s} {'b':>4s} {'c':>4s} {'p':>9s} {'p_holm':>9s}  verdict")
        for m, (b, c, p), pa in zip(names, res, adj):
            verdict = (f"{ma} better" if b > c else f"{mb} better" if c > b else "tie") if pa < 0.05 else "no significant difference"
            print(f"{m:36s} {b:4d} {c:4d} {p:9.4f} {pa:9.4f}  {verdict}")
            rows.append(["mode_vs_mode", f"{ma}_vs_{mb}", m, "", b, c, p, pa, verdict])

    fn = "mcnemar_909.csv" if args.heldout else "mcnemar_1009.csv"
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "mode_or_pair", "model", "baseline", "b_A_right_B_wrong",
                    "c_A_wrong_B_right", "p_exact", "p_holm", "verdict"])
        w.writerows(rows)
    print(f"\nsaved {fn}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["heldout", "mcnemar"])
    ap.add_argument("dirs", nargs="+", help="one or more results folders")
    ap.add_argument("--screen", help="a result file that holds exactly the 100 screen flows")
    ap.add_argument("--heldout", action="store_true", help="(mcnemar) use only the 909 held-out flows")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="TEXT",
                    help="skip result files whose name contains any of these, e.g. --exclude deepseek-r1_7b")
    a = ap.parse_args()
    runs = load_runs(a.dirs)
    if a.exclude:
        drop = [k for k in runs if any(x in k for x in a.exclude)]
        for k in drop:
            del runs[k]
        print(f"excluded {len(drop)} result files matching {a.exclude}")
    print(f"loaded {len(runs)} result files, {len(usable(runs))} with >= 1,000 test flows\n")
    (cmd_heldout if a.cmd == "heldout" else cmd_mcnemar)(runs, a)


if __name__ == "__main__":
    main()