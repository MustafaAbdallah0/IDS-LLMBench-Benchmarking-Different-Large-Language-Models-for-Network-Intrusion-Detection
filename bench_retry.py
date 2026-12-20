#!/usr/bin/env python3
"""
LLM benchmark for binary intrusion detection (Normal vs Attack) through the
Purdue GenAI Studio (Open WebUI) OpenAI-compatible API.

Steps:
  python bench.py sample                      # build fixed fewshot/val/test splits
  python bench.py run --models gemma3:12b gemma3:27b --mode zeroshot
  python bench.py run --models gemma3:12b --mode fewshot
  python bench.py report                      # metrics + ensembles

Key is read from the GENAI_API_KEY environment variable (never from code).
"""
import argparse, glob, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

try:  # use the operating system certificate store (fixes SSL errors on campus networks)
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

BASE_URL = os.environ.get("GENAI_BASE", "https://genai.rcac.purdue.edu/api")
DATA = "data/IDS2025.csv"
SPLITS = "data/splits.csv"
RESULTS = "results"
LABEL_COL = "newLabel"

# Compact feature set (drops Source Port: ephemeral port, not a behaviour signal)
FEATURES = [
    "Destination Port", "Protocol", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Mean",
    "Bwd Packet Length Max", "Bwd Packet Length Mean",
    "Flow Bytess", "Flow Packetss",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Fwd IAT Mean", "Bwd IAT Mean",
    "Fwd PSH Flags", "Fwd Header Length", "Bwd Header Length",
    "Packet Length Mean", "Packet Length Std",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "Down Up Ratio", "Average Packet Size",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Idle Mean",
]

SYSTEM = (
    "You are a network intrusion detection system. You receive ONE network flow "
    "described by CICFlowMeter features (durations and inter-arrival times are in "
    "microseconds; lengths in bytes). Decide whether the flow is BENIGN or an ATTACK "
    "(for example DoS/DDoS, port scan, brute force, web attack, botnet, infiltration). "
    'Answer with ONLY one JSON object, no other text: {"label": "BENIGN" or "ATTACK", '
    '"confidence": a number between 0 and 1}'
)

REASONING_HINTS = ("deepseek-r1", "qwen3", "qwq", "gpt-oss")


# ---------------------------------------------------------------- throttle
_tlock = threading.Lock()
_state = {"interval": 0.0, "next": 0.0, "base": 0.0, "last_slow": 0.0}


def throttle():
    """Space requests at least `interval` seconds apart across all threads."""
    with _tlock:
        now = time.time()
        wait = max(0.0, _state["next"] - now)
        _state["next"] = max(now, _state["next"]) + _state["interval"]
    if wait:
        time.sleep(wait)


def slow_down(cooldown, factor=1.5, floor=2.0, cap=30.0):
    """Slow the pace once per rate-limit event, not once per worker."""
    with _tlock:
        now = time.time()
        if now - _state["last_slow"] < cooldown:
            return False
        _state["last_slow"] = now
        _state["interval"] = min(cap, max(floor, _state["interval"] * factor))
        return True


def speed_up():
    """Recover gradually toward the base pace after successful requests."""
    with _tlock:
        if _state["interval"] > _state["base"]:
            _state["interval"] = max(_state["base"], _state["interval"] * 0.97)


# ----------------------------------------------------------------- helpers
def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    if v == int(v) and abs(v) < 1e15:
        return int(v)
    return float(f"{v:.5g}")


def flow_dict(row):
    return {k: fmt(row[k]) for k in FEATURES}


def load_data():
    if not os.path.exists(DATA):
        for x in ("IDS2025.xlsx", "data/IDS2025.xlsx"):
            if os.path.exists(x):
                print(f"Converting {x} to CSV once (takes a minute)...")
                os.makedirs("data", exist_ok=True)
                pd.read_excel(x).to_csv(DATA, index=False)
                break
        else:
            sys.exit("Put IDS2025.xlsx (or data/IDS2025.csv) next to bench.py")
    df = pd.read_csv(DATA)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df["idx"] = np.arange(len(df))
    df["binary"] = (df[LABEL_COL] != "Normal").astype(int)
    return df


# ------------------------------------------------------------------ sample
def take(pool, n, seed, min_per_attack=5):
    """Stratified: n/2 Normal, n/2 attacks spread over attack types (>= min each)."""
    rng = np.random.default_rng(seed)
    chosen = []
    normal = pool[pool[LABEL_COL] == "Normal"]
    chosen.append(normal.sample(n // 2, random_state=int(rng.integers(1e9))))
    att = pool[pool[LABEL_COL] != "Normal"]
    counts = att[LABEL_COL].value_counts()
    for c, cnt in counts.items():
        q = max(min_per_attack, round((n // 2) * cnt / counts.sum()))
        q = min(q, cnt)
        chosen.append(att[att[LABEL_COL] == c].sample(q, random_state=int(rng.integers(1e9))))
    return pd.concat(chosen)


def cmd_sample(a):
    os.makedirs("data", exist_ok=True)
    df = load_data()
    # the first 8 flows of the earlier version are only excluded, so val/test stay identical
    old = pd.concat([
        df[df.binary == 0].sample(4, random_state=a.seed),
        df[(df.binary == 1) & (df[LABEL_COL] != "Infiltration")].sample(4, random_state=a.seed),
    ])
    rest = df[~df.idx.isin(old.idx)]
    val = take(rest, a.n_val, a.seed + 1, min_per_attack=3)
    rest = rest[~rest.idx.isin(val.idx)]
    test = take(rest, a.n_test, a.seed + 2, min_per_attack=8)
    rest = rest[~rest.idx.isin(test.idx)]
    # diverse fixed few-shot examples: 4 benign + 1 of every attack type, shuffled
    parts = [rest[rest.binary == 0].sample(4, random_state=a.seed + 3)]
    for c in sorted(rest[rest.binary == 1][LABEL_COL].unique()):
        parts.append(rest[rest[LABEL_COL] == c].sample(1, random_state=a.seed + 3))
    shots = pd.concat(parts).sample(frac=1, random_state=a.seed + 4)
    rest = rest[~rest.idx.isin(shots.idx)]
    # labeled pool used for retrieval few-shot and the pool-trained baseline
    pool = take(rest, a.n_pool, a.seed + 5, min_per_attack=10)
    out = pd.concat([shots.assign(split="shot"), val.assign(split="val"),
                     test.assign(split="test"), pool.assign(split="pool")])
    out[["idx", "split", LABEL_COL, "binary"]].to_csv(SPLITS, index=False)
    print(out.groupby(["split", LABEL_COL]).size())


# --------------------------------------------------------------------- run
def build_messages(row, shots, mode):
    msgs = [{"role": "system", "content": SYSTEM}]
    if mode in ("fewshot", "retrieval"):
        for _, s in shots.iterrows():
            msgs.append({"role": "user", "content": "Flow: " + json.dumps(flow_dict(s))})
            msgs.append({"role": "assistant", "content": json.dumps(
                {"label": "ATTACK" if s.binary else "BENIGN", "confidence": 0.9})})
    msgs.append({"role": "user", "content": "Flow: " + json.dumps(flow_dict(row))})
    return msgs


def call_api(model, messages, max_tokens, truth, key, timeout):
    import requests
    if model.startswith("mock:"):  # offline pipeline test only
        rnd = random.Random(hash((model, json.dumps(messages[-1]))) & 0xFFFF)
        acc = {"mock:good": 0.9, "mock:ok": 0.8, "mock:weak": 0.65}.get(model, 0.5)
        pred = truth if rnd.random() < acc else 1 - truth
        conf = round(rnd.uniform(0.6, 0.99), 2)
        return json.dumps({"label": "ATTACK" if pred else "BENIGN", "confidence": conf})
    body = {"model": model, "temperature": 0, "seed": 0, "max_tokens": max_tokens,
            "messages": messages, "stream": False}
    r = requests.post(f"{BASE_URL}/chat/completions", timeout=timeout,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json=body)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"].get("content") or ""


ATTACK_WORDS = ("ATTACK", "MALICIOUS", "INTRUSION", "DOS", "DDOS", "SCAN", "BRUTE", "BOTNET",
                "INFILTRAT", "EXPLOIT")


def label_of(text):
    """1 = attack, 0 = benign, None = not a usable label. 'NO ATTACK' is benign."""
    u = str(text).upper()
    if re.search(r"\b(NO|NOT|NON)[\s_\-]*(AN?\s+)?(ATTACK|MALICIOUS|THREAT|INTRUSION)", u):
        return 0
    if "BENIGN" in u or "NORMAL" in u or "LEGIT" in u:
        return 0
    if any(w in u for w in ATTACK_WORDS):
        return 1
    return None


def parse(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    t = re.sub(r"<think>.*", "", t, flags=re.S | re.I)  # unterminated reasoning
    for o in reversed(re.findall(r"\{[^{}]*\}", t, flags=re.S)):
        try:
            j = json.loads(o)
        except Exception:
            continue
        label = label_of(j.get("label", ""))
        if label is not None:
            try:
                conf = min(1.0, max(0.0, float(j.get("confidence"))))
            except Exception:
                conf = None
            return label, conf
    m = re.findall(r'"label"\s*:\s*"([^"]*)', t)      # truncated JSON such as {"label": "Benign
    if m and label_of(m[-1]) is not None:
        return label_of(m[-1]), None
    m = re.findall(r"\b(NOT?[\s\-]+(?:AN?\s+)?ATTACK|ATTACK|BENIGN)\b", t.upper())
    if m:
        return label_of(m[-1]), None
    return None, None


def cmd_run(a):
    key = os.environ.get("GENAI_API_KEY", "")
    if not key and not all(m.startswith("mock:") for m in a.models):
        sys.exit("Set GENAI_API_KEY first (see README).")
    os.makedirs(RESULTS, exist_ok=True)
    df = load_data().set_index("idx", drop=False)
    sp = pd.read_csv(SPLITS)
    shots = df.loc[sp[sp.split == "shot"].idx]
    items = sp[sp.split.isin(a.splits)]
    if a.limit:
        items = pd.concat([items[items.split == sp].sample(min(a.limit, int((items.split == sp).sum())),
                                                          random_state=0)
                           for sp in items.split.unique()])
    neigh = {}
    if a.mode == "retrieval":
        from sklearn.neighbors import NearestNeighbors
        pool = df.loc[sp[sp.split == "pool"].idx]

        def tf(d):
            return np.log1p(d[FEATURES].clip(lower=0).to_numpy(float))
        Xp = tf(pool); mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
        nn = NearestNeighbors(n_neighbors=a.k).fit((Xp - mu) / sd)
        _, ind = nn.kneighbors((tf(df.loc[items.idx]) - mu) / sd)
        for i, ix in enumerate(items.idx):          # nearest example goes last
            neigh[int(ix)] = pool.iloc[ind[i][::-1]]
    lock = threading.Lock()
    _state["base"] = _state["interval"] = 60.0 / a.rpm if a.rpm else 0.0

    for model in a.models:
        path = f"{RESULTS}/{safe(model)}__{a.mode}.jsonl"
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                done = {r["idx"] for r in map(json.loads, (l for l in f if l.strip()))
                        if not r.get("error") and not (a.retry_empty and r.get("pred") is None)}
        todo = items[~items.idx.isin(done)]
        mt = a.max_tokens or (4096 if any(h in model for h in REASONING_HINTS) else 200)
        print(f"[{model}] {len(todo)} to run ({len(done)} cached), max_tokens={mt}", flush=True)
        if todo.empty:
            continue

        def work(rec):
            row = df.loc[rec.idx]
            msgs = build_messages(row, neigh.get(int(rec.idx), shots), a.mode)
            err, attempt, limited = "", 0, 0
            while attempt < a.retries:
                throttle()
                t0 = time.time()
                try:
                    raw = call_api(model, msgs, mt, int(row.binary), key, a.timeout)
                    lab, conf = parse(raw)
                    speed_up()
                    return {"idx": int(rec.idx), "split": rec.split, "truth": int(row.binary),
                            "type": row[LABEL_COL], "pred": lab, "conf": conf,
                            "latency": round(time.time() - t0, 2), "raw": raw[:2000]}
                except Exception as e:
                    err = str(e)[:400]
                    if "rate limit" in err.lower() or "429" in err:
                        limited += 1          # waiting is not a failed attempt
                        if slow_down(a.rate_wait):
                            print(f"  rate limited; pausing {a.rate_wait}s "
                                  f"(spacing now {_state['interval']:.1f}s)", flush=True)
                        time.sleep(a.rate_wait + random.uniform(0, 10))
                        if limited > 30:
                            break
                        continue
                    attempt += 1
                    time.sleep(2 ** attempt)
            return {"idx": int(rec.idx), "split": rec.split, "truth": int(row.binary),
                    "type": row[LABEL_COL], "pred": None, "conf": None, "latency": None,
                    "raw": "", "error": err}

        n = 0
        with open(path, "a") as out, ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(work, r) for r in todo.itertuples()]
            fails = 0
            for fu in as_completed(futs):
                res = fu.result()
                fails = fails + 1 if res.get("error") else 0
                if fails >= 8:
                    for f_ in futs:
                        f_.cancel()
                    sys.exit("8 requests in a row failed. Last error:\n" + res["error"])
                with lock:
                    out.write(json.dumps(res) + "\n")
                    out.flush()
                n += 1
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)


def cmd_baseline(a):
    from sklearn.ensemble import RandomForestClassifier
    os.makedirs(RESULTS, exist_ok=True)
    df = load_data().set_index("idx", drop=False)
    sp = pd.read_csv(SPLITS)
    cols = [c for c in df.columns if c not in (LABEL_COL, "idx", "binary")]
    ev = sp[sp.split.isin(["val", "test"])]
    sets = {"random_forest_pool": df.loc[sp[sp.split == "pool"].idx],
            "random_forest_full": df[~df.idx.isin(ev.idx)]}
    for name, tr in sets.items():
        rf = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(tr[cols], tr.binary)
        d = df.loc[ev.idx]
        proba = rf.predict_proba(d[cols])[:, 1]
        with open(f"{RESULTS}/{name}__baseline.jsonl", "w") as f:
            for (i, row), p, split in zip(d.iterrows(), proba, ev.split):
                f.write(json.dumps({"idx": int(i), "split": split, "truth": int(row.binary),
                                    "type": row[LABEL_COL], "pred": int(p > 0.5),
                                    "conf": float(max(p, 1 - p)), "latency": None, "raw": ""}) + "\n")
        print(f"{name}: trained on {len(tr)} flows")

    # kNN vote over the same retrieval pool (what the LLM sees in retrieval mode)
    from sklearn.neighbors import NearestNeighbors
    pool = df.loc[sp[sp.split == "pool"].idx]

    def tf(d):
        return np.log1p(d[FEATURES].clip(lower=0).to_numpy(float))
    Xp = tf(pool); mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
    d = df.loc[ev.idx]
    for k in (1, 8):
        nn = NearestNeighbors(n_neighbors=k).fit((Xp - mu) / sd)
        _, ind = nn.kneighbors((tf(d) - mu) / sd)
        frac = pool.binary.to_numpy()[ind].mean(1)
        name = f"knn_k{k}_vote"
        with open(f"{RESULTS}/{name}__baseline.jsonl", "w") as f:
            for (i, row), p, split in zip(d.iterrows(), frac, ev.split):
                f.write(json.dumps({"idx": int(i), "split": split, "truth": int(row.binary),
                                    "type": row[LABEL_COL], "pred": int(p > 0.5),
                                    "conf": float(max(p, 1 - p)), "latency": None, "raw": ""}) + "\n")
        print(f"{name}: written")


# ------------------------------------------------------------------ report
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f1b = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) else 0.0
    return {"acc": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1_attack": f1,
            "macro_f1": (f1 + f1b) / 2, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def load_results():
    runs = {}
    for path in sorted(glob.glob(f"{RESULTS}/*__*.jsonl")):
        name = os.path.basename(path)[:-6]
        rows = [json.loads(l) for l in open(path) if l.strip()]
        for r in rows:                      # apply the current parser to stored raw answers
            if r.get("raw"):
                r["pred"], conf = parse(r["raw"])
                r["conf"] = conf if conf is not None else r.get("conf")
        if rows:
            runs[name] = pd.DataFrame(rows).drop_duplicates("idx", keep="last").set_index("idx")
    return runs


def mcnemar_p(correct_a, correct_b):
    from scipy.stats import binomtest
    b = int(((correct_a == 1) & (correct_b == 0)).sum())
    c = int(((correct_a == 0) & (correct_b == 1)).sum())
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def cmd_report(a):
    runs = load_results()
    if not runs:
        sys.exit("No results yet. Run `python bench.py run ...` first.")
    rows, per_type = [], []
    for name, d in runs.items():
        t = d[d.split == "test"]
        if t.empty:
            continue
        fail = t.pred.isna()
        pred = np.where(fail, 1 - t.truth, t.pred).astype(int)  # parse/API failure = wrong
        m = metrics(t.truth, pred)
        m.update({"run": name, "n_test": len(t), "fail_rate": fail.mean(),
                  "median_latency_s": t.latency.median()})
        rows.append(m)
        for ty, g in t[t.truth == 1].groupby("type"):
            pp = np.where(g.pred.isna(), 0, g.pred)
            per_type.append({"run": name, "attack_type": ty, "n": len(g), "recall": pp.mean()})
    summ = pd.DataFrame(rows).sort_values("f1_attack", ascending=False)
    cols = ["run", "n_test", "acc", "precision", "recall", "f1_attack", "macro_f1", "fpr",
            "fail_rate", "median_latency_s"]
    summ = summ[cols]
    summ.to_csv(f"{RESULTS}/summary.csv", index=False)
    pd.DataFrame(per_type).pivot(index="run", columns="attack_type", values="recall") \
        .to_csv(f"{RESULTS}/per_attack_type_recall.csv")
    pd.set_option("display.width", 200)
    print("\n=== Single models (test split; failures counted as wrong) ===")
    print(summ.round(3).to_string(index=False))

    if a.common:  # everything scored on the flows that all runs share
        common = None
        skipped = []
        use = {}
        for name, d in runs.items():          # ignore runs with (almost) no usable answers,
            ok = int(d[d.split == "test"].pred.notna().sum())   # they would shrink the shared set
            if ok < a.min_flows:
                skipped.append(f"{name} ({ok})")
                continue
            use[name] = d
            ids = set(d[d.split == "test"].index)
            common = ids if common is None else common & ids
        common = common or set()
        if skipped:
            print(f"\nIgnored (fewer than {a.min_flows} answered test flows): " + ", ".join(skipped))
        print(f"\n=== Same {len(common)} test flows for every run ===")
        rows2 = []
        for name, d in use.items():
            t = d.loc[sorted(common)] if common else d.iloc[0:0]
            if t.empty:
                continue
            pred = np.where(t.pred.isna(), 1 - t.truth, t.pred).astype(int)
            m = metrics(t.truth, pred)
            m["run"] = name
            # 95% Wilson interval for accuracy
            n_, p_ = len(t), m["acc"]
            z = 1.96
            den = 1 + z * z / n_
            ctr = (p_ + z * z / (2 * n_)) / den
            half = z * np.sqrt(p_ * (1 - p_) / n_ + z * z / (4 * n_ * n_)) / den
            m["acc_ci95"] = f"{ctr - half:.3f}-{ctr + half:.3f}"
            rows2.append(m)
        c = pd.DataFrame(rows2).sort_values("acc", ascending=False)
        c = c[["run", "acc", "acc_ci95", "precision", "recall", "f1_attack", "fpr"]]
        c.to_csv(f"{RESULTS}/summary_common_flows.csv", index=False)
        print(c.round(3).to_string(index=False))

    # ---------------- ensembles (per mode) -----------------
    for mode in sorted({n.split("__")[1] for n in runs} - {"baseline"}):
        names = [n for n in runs if n.endswith("__" + mode)]
        need = None
        full = []
        for n in names:
            d = runs[n]
            if (d.split == "val").any() and (d.split == "test").any():
                full.append(n)
        if len(full) < 2:
            print(f"\n[{mode}] need >=2 models run on val+test splits for ensembles.")
            continue
        val_idx = runs[full[0]][runs[full[0]].split == "val"].index
        test_idx = runs[full[0]][runs[full[0]].split == "test"].index
        for n in full[1:]:
            val_idx = val_idx.intersection(runs[n][runs[n].split == "val"].index)
            test_idx = test_idx.intersection(runs[n][runs[n].split == "test"].index)

        def signed(n, idx):  # +conf for ATTACK, -conf for BENIGN, 0 when failed
            d = runs[n].loc[idx]
            conf = d.conf.fillna(0.7).clip(0.05, 1.0)
            s = np.where(d.pred == 1, conf, -conf)
            return np.where(d.pred.isna(), 0.0, s)

        def vote(n, idx):
            return signed(n, idx)

        yv = runs[full[0]].loc[val_idx].truth.values
        yt = runs[full[0]].loc[test_idx].truth.values
        f1v = {}
        for n in full:
            pv = (signed(n, val_idx) > 0).astype(int)
            f1v[n] = max(metrics(yv, pv)["f1_attack"], 1e-3)
        top = sorted(full, key=lambda n: -f1v[n])[: a.top_k]
        print(f"\n=== Ensembles [{mode}] using top {len(top)} by validation F1: {top} ===")
        Sv = np.column_stack([signed(n, val_idx) for n in top])
        St = np.column_stack([signed(n, test_idx) for n in top])
        w = np.array([f1v[n] for n in top])
        preds = {
            "majority_vote": (np.sign(np.sign(St).sum(1)) > 0).astype(int),
            "confidence_weighted": ((St * w).sum(1) > 0).astype(int),
        }
        try:
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(Sv, yv)
            preds["stacking_logreg"] = lr.predict(St).astype(int)
        except Exception as e:
            print("stacking skipped:", e)
        best = top[0]
        preds["best_single(val)"] = (signed(best, test_idx) > 0).astype(int)
        res = []
        corr_best = (preds["best_single(val)"] == yt).astype(int)
        for k, p in preds.items():
            m = metrics(yt, p)
            m["ensemble"] = k
            m["mcnemar_p_vs_best_single"] = (np.nan if k == "best_single(val)"
                                             else mcnemar_p((p == yt).astype(int), corr_best))
            res.append(m)
        er = pd.DataFrame(res)[["ensemble", "acc", "precision", "recall", "f1_attack",
                                "macro_f1", "fpr", "mcnemar_p_vs_best_single"]]
        er.to_csv(f"{RESULTS}/ensembles_{mode}.csv", index=False)
        print(er.round(4).to_string(index=False))
        # diversity
        print("\nPairwise disagreement rate on test (higher = more diverse):")
        P = pd.DataFrame({n: (St[:, i] > 0).astype(int) for i, n in enumerate(top)})
        dis = pd.DataFrame({a_: {b_: (P[a_] != P[b_]).mean() for b_ in P} for a_ in P})
        print(dis.round(3).to_string())


def cmd_models(a):
    """List the model names this API key can use (copy them exactly into --models)."""
    import requests
    key = os.environ.get("GENAI_API_KEY", "")
    if not key:
        sys.exit("Set GENAI_API_KEY first (see README).")
    r = requests.get(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
    if r.status_code != 200:
        sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")
    ids = sorted(m.get("id", "") for m in r.json().get("data", []))
    pat = (a.filter or "").lower()
    ids = [i for i in ids if pat in i.lower()]
    print(f"{len(ids)} models" + (f" matching '{a.filter}'" if a.filter else ""))
    for i in ids:
        print(" ", i)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--n-val", type=int, default=300)
    s.add_argument("--n-test", type=int, default=1000); s.add_argument("--n-pool", type=int, default=2000); s.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run"); r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--mode", choices=["zeroshot", "fewshot", "retrieval"], default="zeroshot")
    r.add_argument("--splits", nargs="+", default=["val", "test"])
    r.add_argument("--limit", type=int, default=0, help="max flows per split (quick test)")
    r.add_argument("--workers", type=int, default=3); r.add_argument("--retries", type=int, default=3)
    r.add_argument("--timeout", type=int, default=600)
    r.add_argument("--k", type=int, default=8, help="neighbours for retrieval mode")
    r.add_argument("--rpm", type=float, default=20, help="max requests per minute (0 = no limit)")
    r.add_argument("--rate-wait", type=int, default=60, help="seconds to wait after a rate-limit reply"); r.add_argument("--max-tokens", type=int, default=0); r.add_argument("--retry-empty", action="store_true", help="also retry flows whose earlier answer was empty or unparseable (default: only errors are retried)")
    sub.add_parser("baseline")
    m = sub.add_parser("models"); m.add_argument("filter", nargs="?", default="", help="only names containing this text")
    p = sub.add_parser("report"); p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--common", action="store_true", help="also score all runs on the flows they share")
    p.add_argument("--min-flows", type=int, default=50, help="with --common: ignore runs with fewer answered test flows")
    a = ap.parse_args()
    {"sample": cmd_sample, "run": cmd_run, "report": cmd_report, "baseline": cmd_baseline, "models": cmd_models}[a.cmd](a)


if __name__ == "__main__":
    main()