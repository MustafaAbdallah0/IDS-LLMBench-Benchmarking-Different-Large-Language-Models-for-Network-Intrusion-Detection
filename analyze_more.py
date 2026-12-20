#!/usr/bin/env python3
"""
More analyses on the finished IDS benchmark. Reads result files only (no API calls, no key).

  python analyze_more.py hard    results results_linux --exclude deepseek-r1_7b qwq [--mode retrieval|fewshot|zeroshot|all]
  python analyze_more.py vote    results results_linux --exclude deepseek-r1_7b qwq [--mode retrieval] [--k 3 5 7 11 21]
  python analyze_more.py latency results results_linux --exclude deepseek-r1_7b qwq
  python analyze_more.py ci      results results_linux --exclude deepseek-r1_7b qwq [--boot 2000]
  python analyze_more.py all     results results_linux --exclude deepseek-r1_7b qwq

hard    : which flows most LLMs get wrong; by attack type; compared with RF and kNN errors.
vote    : majority vote of the top-k models. The top-k are chosen on the 100 screen flows and the
          ensemble is scored on the 909 held-out flows, so the choice does not use the scored flows.
latency : median latency per request next to accuracy (descriptive only: different machines and load),
          plus a PNG scatter per mode if matplotlib is installed.
ci      : paired bootstrap 95% intervals for accuracy, F1 and FPR for every model and baseline.
Failed requests count as wrong, as in `bench.py report`. Needs numpy (matplotlib optional).
"""
import argparse, csv, glob, json, os, sys
from collections import Counter
from fractions import Fraction
from math import comb
import numpy as np

MODES = ["retrieval", "fewshot", "zeroshot"]
BASE_KNN, BASE_RF = "knn_k1_vote__baseline", "random_forest_full__baseline"
REASONING = ("qwen3", "deepseek-r1", "gpt-oss")
COLAB = ("gemma3_12b", "gemma3_1b")


# ----------------------------------------------------------------------------- loading
def load_all(dirs, exclude):
    runs, src = {}, {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*__*.jsonl"))):
            name = os.path.basename(p)[:-6]
            if any(x in name for x in exclude):
                continue
            rows = {}
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        if r.get("split") == "test":
                            rows[r["idx"]] = r
            if name in runs and len(rows) <= len(runs[name]):
                continue
            runs[name], src[name] = rows, d
    return runs, src


def screen_ids(runs, override):
    if override:
        rows = {}
        with open(override) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if r.get("split") == "test":
                        rows[r["idx"]] = 1
        return set(rows)
    sets = Counter(frozenset(r) for r in runs.values() if len(r) == 100)
    if not sets:
        sys.exit("No 100-flow screen files found. Pass --screen path/to/a_100_flow_result.jsonl")
    ids, n = sets.most_common(1)[0]
    print(f"100-flow screen: {n} of {sum(sets.values())} screen files share the same 100 flows")
    return set(ids)


class Data:
    pass


def prepare(a):
    runs, src = load_all(a.dirs, a.exclude)
    D = Data()
    D.screen = screen_ids(runs, a.screen)
    use = {k: v for k, v in runs.items() if len(v) >= 1000}
    if not use:
        sys.exit("No result files with >= 1,000 test flows found (check the folder names).")
    ids = None
    for r in use.values():
        ids = set(r) if ids is None else ids & set(r)
    D.ids = sorted(ids)
    D.N = len(D.ids)
    first = next(iter(use.values()))
    D.y = np.array([int(first[i]["truth"]) for i in D.ids])
    typ = []
    for i in D.ids:
        t = None
        for r in use.values():
            t = r[i].get("type")
            if t:
                break
        typ.append(str(t) if t else ("attack" if first[i]["truth"] else "normal"))
    D.typ = np.array(typ)
    D.screen_mask = np.array([i in D.screen for i in D.ids])
    D.runs, D.src = use, src
    D.pred_raw, D.pred, D.correct, D.fail = {}, {}, {}, {}
    for n, r in use.items():
        pr = np.array([r[i].get("pred") if r[i].get("pred") in (0, 1) else -1 for i in D.ids])
        D.pred_raw[n] = pr
        D.fail[n] = (pr == -1)
        D.pred[n] = np.where(pr == -1, 1 - D.y, pr)       # a failure counts as wrong
        D.correct[n] = (D.pred[n] == D.y).astype(int)
    D.names = sorted(use)
    print(f"{len(use)} result files with >= 1,000 flows; {D.N} common test flows "
          f"(attack share {D.y.mean():.3f}); screen {int(D.screen_mask.sum())}, held-out {int((~D.screen_mask).sum())}\n")
    return D


def llms(D, mode):
    return [n for n in D.names if n.endswith("__" + mode)]


def metrics(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, fpr=fpr)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** n)))


def avg_ranks(x):
    x = np.asarray(x, float); order = np.argsort(x); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = avg_ranks(a), avg_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def modes_of(a):
    return MODES if a.mode == "all" else [a.mode]


# ----------------------------------------------------------------------------- hard flows
def cmd_hard(D, a):
    for mode in modes_of(a):
        names = llms(D, mode)
        if not names:
            continue
        M = len(names)
        wrong = np.sum([1 - D.correct[n] for n in names], axis=0)
        frac = wrong / M
        rf = 1 - D.correct[BASE_RF] if BASE_RF in D.correct else None
        kn = 1 - D.correct[BASE_KNN] if BASE_KNN in D.correct else None
        print(f"=== hard flows, {mode} ({M} models) ===")
        edges = [("0 models wrong", frac == 0), ("up to 10%", (frac > 0) & (frac <= 0.10)),
                 ("10-25%", (frac > 0.10) & (frac <= 0.25)), ("25-50%", (frac > 0.25) & (frac <= 0.50)),
                 ("50-90%", (frac > 0.50) & (frac <= 0.90)), ("over 90%", frac > 0.90)]
        print(f"{'share of models wrong':24s} {'flows':>6s} {'Normal':>7s} {'attack':>7s}" +
              (f" {'RF wrong':>9s}" if rf is not None else "") + (f" {'kNN wrong':>10s}" if kn is not None else ""))
        for lab, m in edges:
            line = f"{lab:24s} {int(m.sum()):6d} {int((m & (D.y == 0)).sum()):7d} {int((m & (D.y == 1)).sum()):7d}"
            if rf is not None: line += f" {int(rf[m].sum()):9d}"
            if kn is not None: line += f" {int(kn[m].sum()):10d}"
            print(line)
        print(f"\n{'type':22s} {'flows':>6s} {'mean share wrong':>17s} {'flows >50% wrong':>17s}" +
              (f" {'RF wrong':>9s}" if rf is not None else "") + (f" {'kNN wrong':>10s}" if kn is not None else ""))
        for t in sorted(set(D.typ), key=lambda t: -frac[D.typ == t].mean()):
            m = D.typ == t
            line = f"{t:22s} {int(m.sum()):6d} {frac[m].mean():17.3f} {int((frac[m] > 0.5).sum()):17d}"
            if rf is not None: line += f" {int(rf[m].sum()):9d}"
            if kn is not None: line += f" {int(kn[m].sum()):10d}"
            print(line)
        hard = frac > 0.5
        if rf is not None and hard.sum():
            print(f"\nFlows that more than half of the models get wrong: {int(hard.sum())}; "
                  f"RF gets {int((hard & (rf == 0)).sum())} of them right"
                  + (f", kNN k=1 gets {int((hard & (kn == 0)).sum())} right" if kn is not None else "") + ".")
        if rf is not None and rf.sum():
            print(f"RF errors ({int(rf.sum())} flows): the models get them wrong on average "
                  f"{frac[rf == 1].mean():.2f} of the time, versus {frac[rf == 0].mean():.2f} on the other flows.")
        order = np.argsort(-frac, kind="stable")[:a.top]
        print(f"\nhardest {a.top} flows:")
        print(f"{'idx':>8s} {'type':22s} {'truth':>5s} {'models wrong':>13s}" + (f" {'RF':>4s}" if rf is not None else "") + (f" {'kNN':>4s}" if kn is not None else ""))
        for k in order:
            line = f"{D.ids[k]:8d} {D.typ[k]:22s} {D.y[k]:5d} {int(wrong[k]):6d} of {M:<3d}"
            if rf is not None: line += f" {'ok' if rf[k] == 0 else 'ERR':>4s}"
            if kn is not None: line += f" {'ok' if kn[k] == 0 else 'ERR':>4s}"
            print(line)
        fn = f"hard_flows_{mode}.csv"
        with open(fn, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "type", "truth", "models_wrong", "models_total", "share_wrong", "rf_wrong", "knn_wrong"])
            for k in np.argsort(-frac, kind="stable"):
                w.writerow([D.ids[k], D.typ[k], D.y[k], int(wrong[k]), M, round(float(frac[k]), 4),
                            "" if rf is None else int(rf[k]), "" if kn is None else int(kn[k])])
        print(f"\nsaved {fn}")
        if mode != "retrieval":
            print("(in few-shot and zero-shot many errors are systematic collapses to one answer, so 'hard' flows mostly mirror the class mix)")
        print()


# ----------------------------------------------------------------------------- majority vote
def vote(D, chosen):
    P = np.stack([D.pred_raw[n] for n in chosen])            # k x N, -1 = no answer
    ones = (P == 1).sum(0); valid = (P != -1).sum(0)
    out = np.where(ones * 2 > valid, 1, 0)
    tie = ones * 2 == valid
    lead = np.full(D.N, -1)
    for row in P:                                            # tie: follow the first model with an answer
        lead = np.where((lead == -1) & (row != -1), row, lead)
    out = np.where(tie, lead, out)
    out = np.where(valid == 0, -1, out)
    return np.where(out == -1, 1 - D.y, out)


def cmd_vote(D, a):
    held = ~D.screen_mask
    yh = D.y[held]
    for mode in modes_of(a):
        names = llms(D, mode)
        if not names:
            continue
        scr = {n: D.correct[n][D.screen_mask].mean() for n in names}
        order = sorted(names, key=lambda n: (-scr[n], n))
        print(f"=== majority vote, {mode}: top-k chosen on the 100 screen flows, scored on the {int(held.sum())} held-out flows ===")
        base = {}
        for n in (BASE_RF, BASE_KNN):
            if n in D.pred:
                base[n] = D.pred[n]
        best1 = order[0]
        rows = [("best single (by screen): " + best1.split("__")[0], D.pred[best1], [best1])]
        for k in a.k:
            if k > len(order):
                continue
            ch = order[:k]
            rows.append((f"vote of top {k}", vote(D, ch), ch))
        rows.append((f"vote of all {len(order)}", vote(D, order), order))
        for n, p in base.items():
            rows.append((n.split("__")[0] + " (baseline)", p, None))
        print(f"{'predictor':42s} {'acc':>6s} {'F1':>6s} {'FPR':>6s} {'recall':>7s}   vs RF (b/c, p)      vs kNN (b/c, p)")
        for lab, p, ch in rows:
            m = metrics(yh, p[held])
            line = f"{lab:42s} {m['acc']:6.3f} {m['f1']:6.3f} {m['fpr']:6.3f} {m['rec']:7.3f}"
            for bn in (BASE_RF, BASE_KNN):
                if bn in D.pred and not lab.startswith(bn.split('__')[0]):
                    ca = (p[held] == yh); cb = (D.pred[bn][held] == yh)
                    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
                    line += f"   {b:3d}/{c:<3d} p={mcnemar_exact(b, c):7.4f}"
                else:
                    line += " " * 24
            print(line)
        print("top-k order (screen accuracy):", ", ".join(f"{n.split('__')[0]} {scr[n]:.2f}" for n in order[:max(a.k + [3])]))
        print("note: the screen has only 100 flows, so ties in the choice are common (broken alphabetically); "
              "b = ensemble right and baseline wrong, c = the reverse; p is a single uncorrected test.\n")


# ----------------------------------------------------------------------------- latency
def cmd_latency(D, a):
    med = {}
    for n in D.names:
        v = [float(r["latency"]) for r in D.runs[n].values()
             if isinstance(r.get("latency"), (int, float)) and r.get("latency") is not None and not r.get("error")]
        med[n] = float(np.median(v)) if v else float("nan")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
        print("(matplotlib not installed: tables only; `pip install matplotlib` for the PNG scatter)\n")
    for mode in MODES:
        names = llms(D, mode)
        if not names:
            continue
        rows = []
        for n in names:
            m = n.split("__")[0]
            grp = "reasoning" if m.startswith(REASONING) else "non-reasoning"
            mach = "Colab" if m.startswith(COLAB) else os.path.basename(os.path.normpath(D.src[n]))
            rows.append((m, grp, mach, med[n], D.correct[n].mean()))
        rows.sort(key=lambda r: r[3])
        print(f"=== accuracy and median latency per request, {mode} (descriptive: machines, workers and load differ) ===")
        print(f"{'model':32s} {'group':14s} {'source':14s} {'median s':>9s} {'acc':>6s}")
        for m, g, s, l, acc in rows:
            print(f"{m:32s} {g:14s} {s:14s} {l:9.2f} {acc:6.3f}")
        lat = [r[3] for r in rows]; acc = [r[4] for r in rows]
        print(f"Spearman correlation accuracy vs latency over all models: {spearman(lat, acc):.2f}")
        for g in ("non-reasoning", "reasoning"):
            sel = [r for r in rows if r[1] == g]
            if len(sel) > 3:
                print(f"  within {g} ({len(sel)} models): {spearman([r[3] for r in sel], [r[4] for r in sel]):.2f}")
        if plt is not None:
            fig, ax = plt.subplots(figsize=(8, 5.5))
            for g, mk in (("non-reasoning", "o"), ("reasoning", "s")):
                sel = [r for r in rows if r[1] == g and r[3] > 0]
                ax.scatter([r[3] for r in sel], [r[4] for r in sel], marker=mk, label=g, s=36)
                for m, _, s, l, acc_ in sel:
                    ax.annotate(m + (" ‡" if s == "Colab" else ""), (l, acc_), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
            ax.set_xscale("log"); ax.set_xlabel("median latency per request (s, log scale)"); ax.set_ylabel(f"accuracy ({mode})")
            ax.set_title(f"Accuracy vs latency, {mode} (descriptive; machines differ; ‡ = Colab)")
            ax.grid(alpha=0.25); ax.legend()
            fig.tight_layout(); fn = f"acc_vs_latency_{mode}.png"; fig.savefig(fn, dpi=160); plt.close(fig)
            print(f"saved {fn}")
        print()
    with open("latency_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "median_latency_s", "accuracy"])
        for n in D.names:
            w.writerow([n, round(med[n], 3), round(float(D.correct[n].mean()), 4)])
    print("saved latency_summary.csv")


# ----------------------------------------------------------------------------- bootstrap intervals
def cmd_ci(D, a):
    rng = np.random.default_rng(a.seed)
    B = a.boot
    idx = rng.integers(0, D.N, size=(B, D.N))
    yB = D.y[idx].astype(np.int32)
    rows = []
    for mode in modes_of(a):
        names = llms(D, mode) + [n for n in (BASE_RF, BASE_KNN) if n in D.pred]
        res = []
        for n in names:
            pB = D.pred[n][idx].astype(np.int32)
            tp = (yB * pB).sum(1); fp = ((1 - yB) * pB).sum(1)
            fn = (yB * (1 - pB)).sum(1); tn = D.N - tp - fp - fn
            acc = (tp + tn) / D.N
            f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
            fpr = np.where(fp + tn > 0, fp / np.maximum(fp + tn, 1), 0.0)
            pt = metrics(D.y, D.pred[n])
            ci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
            res.append((n.split("__")[0] + (" (baseline)" if n.endswith("__baseline") else ""),
                        pt["acc"], ci(acc), pt["f1"], ci(f1), pt["fpr"], ci(fpr)))
            rows.append([mode, res[-1][0], pt["acc"], *ci(acc), pt["f1"], *ci(f1), pt["fpr"], *ci(fpr)])
        res.sort(key=lambda r: -r[1])
        print(f"=== bootstrap 95% intervals, {mode} ({B} paired resamples of the {D.N} flows) ===")
        print(f"{'model':34s} {'acc':>6s} {'[95% CI]':>15s} {'F1':>6s} {'[95% CI]':>15s} {'FPR':>6s} {'[95% CI]':>15s}")
        for m, a0, ac, f0, fc, p0, pc in res:
            print(f"{m:34s} {a0:6.3f} [{ac[0]:.3f},{ac[1]:.3f}] {f0:6.3f} [{fc[0]:.3f},{fc[1]:.3f}] {p0:6.3f} [{pc[0]:.3f},{pc[1]:.3f}]")
        print()
    with open("ci_bootstrap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "model", "acc", "acc_lo", "acc_hi", "f1", "f1_lo", "f1_hi", "fpr", "fpr_lo", "fpr_hi"])
        w.writerows([[r[0], r[1]] + [round(float(x), 4) for x in r[2:]] for r in rows])
    print("saved ci_bootstrap.csv  (intervals are percentile bootstrap, resampling flows with the same draws for every model)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hard", "vote", "latency", "ci", "all"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="TEXT")
    ap.add_argument("--screen", help="a result file holding exactly the 100 screen flows")
    ap.add_argument("--mode", default="retrieval", choices=MODES + ["all"])
    ap.add_argument("--k", nargs="*", type=int, default=[3, 5, 7, 11])
    ap.add_argument("--top", type=int, default=15, help="(hard) how many hardest flows to list")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    D = prepare(a)
    if a.cmd in ("hard", "all"): cmd_hard(D, a)
    if a.cmd in ("vote", "all"): cmd_vote(D, a)
    if a.cmd in ("latency", "all"): cmd_latency(D, a)
    if a.cmd in ("ci", "all"):
        if a.cmd == "all": a.mode = "all"
        cmd_ci(D, a)


if __name__ == "__main__":
    main()
