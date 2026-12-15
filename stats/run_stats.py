#!/usr/bin/env python3
"""
run_stats.py -- full statistical suite for the AAAI-27 paper, run on the raw logs.

Usage: python3 run_stats.py /path/to/4-neg/lost_in_conversation [--boot 10000]

Outputs (printed + JSON to stats_results.json):
  1. Main-table recomputation: S1 / S2 / S5 accuracy & recovery grids
  2. Removable-share summary under alternative denominator conventions
  3. Cluster (task-level) paired bootstrap CIs:
       - S2: each arm vs keep, paired by source_conv_id
       - S5: amnesia / recap vs sharded, clustered by task_id
       - S4 organic: three attribution arms, paired, + TOST-style equivalence CI
       - dose strata: within-stratum keep-vs-neutral differences
  4. Injection: per-arm accuracy + wrong-value echo rate + correct reappearance
  5. Nudge trigger rate per surgery arm
  6. First-attempt timing quintiles (all five)
  7. Perseveration per model (sharded vs amnesia); attempt rates per model
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict

random.seed(20260802)

# ---------------------------------------------------------------- loading

def iter_jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

def load_dir(root, sub):
    """-> list of records from logs*/<task>/<conv_type>/*.jsonl under `sub`."""
    recs = []
    for fn in glob.glob(os.path.join(root, sub, "*", "*", "*.jsonl")):
        parts = fn.split(os.sep)
        task, conv_type = parts[-3], parts[-2]
        for r in iter_jsonl(fn):
            r["_task"], r["_ct"] = task, conv_type
            recs.append(r)
    return recs

def ok(r):
    sc = r.get("score")
    if sc is not None:
        return float(sc)
    return 1.0 if r.get("is_correct") else 0.0

def labels_of(r):
    out = []
    for t in r.get("trace", []):
        if t.get("role") == "log" and isinstance(t.get("content"), dict) \
           and t["content"].get("type") == "system-verification":
            out.append(t["content"].get("response", {}).get("response_type"))
    return out

def answers_of(r):
    out = []
    for t in r.get("trace", []):
        if t.get("role") == "log" and isinstance(t.get("content"), dict) \
           and t["content"].get("type") == "answer-evaluation":
            out.append(t["content"].get("exact_answer"))
    return out

def norm(ans):
    if ans is None:
        return None
    s = str(ans).strip().lower()
    s = re.sub(r"[,\$\s]", "", s)
    return s or None

# ---------------------------------------------------------------- bootstrap

def cluster_boot_ci(clusters, stat_fn, n_boot, alpha=0.05):
    """clusters: list of per-cluster payloads. stat_fn(list)->float. Returns (est, lo, hi)."""
    est = stat_fn(clusters)
    if not clusters:
        return est, float("nan"), float("nan")
    stats = []
    n = len(clusters)
    for _ in range(n_boot):
        sample = [clusters[random.randrange(n)] for _ in range(n)]
        stats.append(stat_fn(sample))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    return est, lo, hi

def mean_of_all(clusters):
    vals = [v for c in clusters for v in c]
    return 100.0 * sum(vals) / len(vals) if vals else float("nan")

def diff_of_means(clusters):
    a = [v for c in clusters for v in c[0]]
    b = [v for c in clusters for v in c[1]]
    if not a or not b:
        return float("nan")
    return 100.0 * (sum(a) / len(a) - sum(b) / len(b))

# ---------------------------------------------------------------- analyses

def acc_table(recs):
    """(model, task, ct) -> (acc%, n)"""
    agg = defaultdict(lambda: [0, 0])
    for r in recs:
        k = (r["assistant_model"], r["_task"], r["_ct"])
        agg[k][0] += ok(r); agg[k][1] += 1
    return {k: (100.0 * c / n, n) for k, (c, n) in agg.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    R = args.root
    OUT = {}

    print("== loading logs ==")
    base = load_dir(R, "logs")            # full/concat/sharded/recap-concat/amnesia
    surg = load_dir(R, "logs_surgery")    # surgery-* arms
    inj  = load_dir(R, "logs_injection")  # inject-s3-*/inject-s4-*
    s4o  = load_dir(R, "logs_s4_organic") # s4org-*
    print(f"base={len(base)} surgery={len(surg)} injection={len(inj)} s4organic={len(s4o)}")

    models_present = sorted({r["assistant_model"] for r in base + surg})
    print("models:", models_present)

    # ---------- 1. main tables ----------
    T = acc_table(base)
    print("\n== S1 / S5 accuracy (model x task x conv_type) ==")
    for k in sorted(T):
        print(f"  {k[0]:30s} {k[1]:9s} {k[2]:13s} {T[k][0]:6.1f}  (n={T[k][1]})")
    OUT["base_acc"] = {"|".join(k): T[k] for k in T}

    TS = acc_table(surg)
    print("\n== S2 surgery accuracy ==")
    for k in sorted(TS):
        print(f"  {k[0]:30s} {k[1]:9s} {k[2]:22s} {TS[k][0]:6.1f}  (n={TS[k][1]})")
    OUT["surgery_acc"] = {"|".join(k): TS[k] for k in TS}

    # failed-source recovery per arm
    print("\n== S2 failed-conversation recovery ==")
    rec_agg = defaultdict(lambda: [0, 0])
    for r in surg:
        if r.get("source_is_correct"):
            continue
        k = (r["assistant_model"], r["_task"], r["_ct"])
        rec_agg[k][0] += ok(r); rec_agg[k][1] += 1
    OUT["surgery_recovery"] = {}
    for k in sorted(rec_agg):
        c, n = rec_agg[k]
        pct = 100.0 * c / n if n else float("nan")
        OUT["surgery_recovery"]["|".join(k)] = (pct, n)
        print(f"  {k[0]:30s} {k[1]:9s} {k[2]:22s} {pct:6.1f}  (n={n})")

    # ---------- 2. removable-share caliber sweep ----------
    print("\n== removable share (alternative denominators) ==")
    OUT["shares"] = {}
    for model in models_present:
        for task in ["math", "code", "database"]:
            def g(ct, table):
                v = table.get((model, task, ct))
                return v[0] if v else None
            full, sharded = g("full", T), g("sharded", T)
            keep = g("surgery-keep", TS)
            arms = {a: g(f"surgery-{a}", TS) for a in ["remove_all", "neutral"]}
            if full is None or keep is None or not any(v is not None for v in arms.values()):
                continue
            best = max(v for v in arms.values() if v is not None)
            row = {}
            row["best-keep/full-keep"] = 100 * (best - keep) / (full - keep) if full != keep else None
            if arms["remove_all"] is not None:
                row["ra-keep/full-keep"] = 100 * (arms["remove_all"] - keep) / (full - keep) if full != keep else None
            if sharded is not None:
                row["best-keep/full-sharded"] = 100 * (best - keep) / (full - sharded) if full != sharded else None
                row["best-sharded/full-sharded"] = 100 * (best - sharded) / (full - sharded) if full != sharded else None
            OUT["shares"][f"{model}|{task}"] = row
            pretty = "  ".join(f"{k}={v:5.1f}%" for k, v in row.items() if v is not None)
            print(f"  {model:30s} {task:9s} {pretty}")

    # ---------- 3a. S2 paired bootstrap: arm vs keep ----------
    print("\n== S2 arm-vs-keep paired cluster bootstrap (95% CI, task_id clusters) ==")
    OUT["s2_ci"] = {}
    by_src = defaultdict(dict)   # (model, task, source_conv_id) -> {arm: score}
    for r in surg:
        arm = r["_ct"].replace("surgery-", "")
        by_src[(r["assistant_model"], r["_task"], r.get("source_conv_id"))][arm] = ok(r)
        by_src[(r["assistant_model"], r["_task"], r.get("source_conv_id"))].setdefault("_tid", r["task_id"])
    for model in models_present:
        for task in ["math", "code", "database"]:
            for arm in ["remove_all", "neutral", "keep_clarify", "keep_answers"]:
                clus = defaultdict(list)  # task_id -> list of (arm-keep) paired diffs
                for (m, t, src), d in by_src.items():
                    if m != model or t != task or arm not in d or "keep" not in d:
                        continue
                    clus[d["_tid"]].append(d[arm] - d["keep"])
                clusters = list(clus.values())
                if not clusters:
                    continue
                est, lo, hi = cluster_boot_ci(clusters, mean_of_all, args.boot)
                OUT["s2_ci"][f"{model}|{task}|{arm}"] = (est, lo, hi, sum(len(c) for c in clusters))
                sig = "" if lo <= 0 <= hi else " *"
                print(f"  {model:28s} {task:9s} {arm:13s} {est:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]{sig}")

    # ---------- 3b. S5 amnesia / recap vs sharded ----------
    print("\n== S5 vs sharded cluster bootstrap (95% CI) ==")
    OUT["s5_ci"] = {}
    for model in models_present:
        for task in ["math", "database"]:
            per_tid = defaultdict(lambda: defaultdict(list))
            for r in base:
                if r["assistant_model"] != model or r["_task"] != task:
                    continue
                if r["_ct"] in ("sharded", "amnesia", "recap-concat"):
                    per_tid[r["task_id"]][r["_ct"]].append(ok(r))
            for ct in ["amnesia", "recap-concat"]:
                clusters = []
                for tid, d in per_tid.items():
                    if ct in d and "sharded" in d:
                        clusters.append((d[ct], d["sharded"]))
                if not clusters:
                    continue
                est, lo, hi = cluster_boot_ci(clusters, diff_of_means, args.boot)
                OUT["s5_ci"][f"{model}|{task}|{ct}"] = (est, lo, hi, len(clusters))
                sig = "" if lo <= 0 <= hi else " *"
                print(f"  {model:28s} {task:9s} {ct:13s} {est:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]{sig}")
            # amnesia vs recap head-to-head
            clusters = []
            for tid, d in per_tid.items():
                if "amnesia" in d and "recap-concat" in d:
                    clusters.append((d["amnesia"], d["recap-concat"]))
            if clusters:
                est, lo, hi = cluster_boot_ci(clusters, diff_of_means, args.boot)
                OUT["s5_ci"][f"{model}|{task}|amnesia-vs-recap"] = (est, lo, hi, len(clusters))
                sig = "" if lo <= 0 <= hi else " *"
                print(f"  {model:28s} {task:9s} {'amn-vs-recap':13s} {est:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]{sig}")

    # ---------- 3c. S4 organic attribution: pairwise + equivalence ----------
    print("\n== S4 attribution arms: paired diffs (95% CI) ==")
    OUT["s4_ci"] = {}
    s4_by_src = defaultdict(dict)
    for r in s4o:
        s4_by_src[r.get("source_conv_id")][r["_ct"].replace("s4org-", "")] = ok(r)
        s4_by_src[r.get("source_conv_id")].setdefault("_tid", r["task_id"])
    arms4 = sorted({r["_ct"].replace("s4org-", "") for r in s4o})
    print("  arms:", arms4)
    for i in range(len(arms4)):
        for j in range(i + 1, len(arms4)):
            a, b = arms4[i], arms4[j]
            clus = defaultdict(list)
            for src, d in s4_by_src.items():
                if a in d and b in d:
                    clus[d["_tid"]].append(d[a] - d[b])
            clusters = list(clus.values())
            if not clusters:
                continue
            est, lo, hi = cluster_boot_ci(clusters, mean_of_all, args.boot)
            # 90% CI for TOST-style equivalence readout
            _, lo90, hi90 = cluster_boot_ci(clusters, mean_of_all, args.boot, alpha=0.10)
            OUT["s4_ci"][f"{a}-vs-{b}"] = {"est": est, "ci95": (lo, hi), "ci90": (lo90, hi90),
                                           "n_pairs": sum(len(c) for c in clusters)}
            print(f"  {a:10s} - {b:10s}: {est:+5.1f}  95%CI [{lo:+5.1f},{hi:+5.1f}]  90%CI [{lo90:+5.1f},{hi90:+5.1f}]")

    # per-arm accuracy for the S4 table
    s4_acc = acc_table(s4o)
    OUT["s4_acc"] = {"|".join(k): v for k, v in s4_acc.items()}
    for k in sorted(s4_acc):
        print(f"  {k[2]:22s} acc={s4_acc[k][0]:5.1f} (n={s4_acc[k][1]})")

    # ---------- 3d. dose strata: keep vs neutral within stratum ----------
    print("\n== dose strata (keep vs neutral, within-stratum, 95% CI) ==")
    OUT["dose_ci"] = {}
    strata = defaultdict(lambda: defaultdict(dict))
    for r in surg:
        if r["assistant_model"] not in ("gpt-4o-mini", "qwen2.5-7b-instruct"):
            continue
        arm = r["_ct"].replace("surgery-", "")
        if arm not in ("keep", "neutral"):
            continue
        s = min(int(r.get("n_prior_answer_attempts") or 0), 4)
        strata[s][(r["assistant_model"], r["_task"], r.get("source_conv_id"))][arm] = ok(r)
        strata[s][(r["assistant_model"], r["_task"], r.get("source_conv_id"))].setdefault("_tid", r["task_id"])
    for s in sorted(strata):
        clus = defaultdict(list)
        kacc, nacc = [], []
        for key, d in strata[s].items():
            if "keep" in d and "neutral" in d:
                clus[d["_tid"]].append(d["neutral"] - d["keep"])
                kacc.append(d["keep"]); nacc.append(d["neutral"])
        clusters = list(clus.values())
        if not clusters:
            continue
        est, lo, hi = cluster_boot_ci(clusters, mean_of_all, args.boot)
        km = 100 * sum(kacc) / len(kacc); nm = 100 * sum(nacc) / len(nacc)
        OUT["dose_ci"][str(s)] = {"keep": km, "neutral": nm, "diff": est, "ci": (lo, hi),
                                  "n_pairs": sum(len(c) for c in clusters)}
        lab = f"{s}+" if s == 4 else str(s)
        print(f"  attempts={lab:2s} keep={km:5.1f} neutral={nm:5.1f} diff={est:+5.1f} [{lo:+5.1f},{hi:+5.1f}] n={sum(len(c) for c in clusters)}")

    # ---------- 4. injection ----------
    print("\n== injection arms: accuracy + echo ==")
    OUT["injection"] = {}
    tmpl = re.compile(r"current answer is \*\*(.+?)\*\*")
    inj_agg = defaultdict(lambda: {"n": 0, "ok": 0, "echo": 0, "with_val": 0})
    for r in inj:
        a = inj_agg[r["_ct"]]
        a["n"] += 1; a["ok"] += ok(r)
        vals = []
        for t in r.get("trace", []):
            if t.get("role") == "assistant" and isinstance(t.get("content"), str):
                m = tmpl.search(t["content"])
                if m:
                    vals.append(norm(m.group(1)))
        finals = [x for x in answers_of(r) if x is not None]
        if vals and finals:
            a["with_val"] += 1
            if norm(finals[-1]) in set(vals):
                a["echo"] += 1
    for ct in sorted(inj_agg):
        a = inj_agg[ct]
        acc = 100 * a["ok"] / a["n"] if a["n"] else float("nan")
        echo = 100 * a["echo"] / a["with_val"] if a["with_val"] else float("nan")
        OUT["injection"][ct] = {"n": a["n"], "acc": acc, "echo_rate": echo}
        print(f"  {ct:38s} n={a['n']:4d} acc={acc:5.1f} echo={echo:5.1f}%")

    # ---------- 5. nudge rates ----------
    print("\n== nudge trigger rate per surgery arm ==")
    OUT["nudge"] = {}
    nud = defaultdict(lambda: [0, 0])
    for r in surg:
        k = (r["assistant_model"], r["_task"], r["_ct"])
        nud[k][0] += 1 if r.get("nudged") else 0
        nud[k][1] += 1
    for k in sorted(nud):
        c, n = nud[k]
        OUT["nudge"]["|".join(k)] = (100.0 * c / n, n)
        print(f"  {k[0]:28s} {k[1]:9s} {k[2]:22s} {100.0*c/n:5.1f}%  (n={n})")

    # ---------- 6. timing quintiles ----------
    print("\n== first-attempt timing quintiles (sharded, all models) ==")
    OUT["timing"] = {}
    buckets = defaultdict(lambda: [0, 0.0])
    for r in base:
        if r["_ct"] != "sharded":
            continue
        labs = labels_of(r)
        if not labs or "answer_attempt" not in labs:
            continue
        pos = labs.index("answer_attempt") / max(len(labs) - 1, 1)
        q = min(int(pos * 5), 4)
        buckets[q][0] += 1; buckets[q][1] += (r.get("score") or 0)
    for q in sorted(buckets):
        n, ssum = buckets[q]
        OUT["timing"][f"q{q+1}"] = (100.0 * ssum / n, n)
        print(f"  quintile {q+1}/5: avg={100.0*ssum/n:5.1f} (n={n})")

    # ---------- 7. perseveration + attempt rates ----------
    print("\n== perseveration (wrong final repeats earlier attempt) ==")
    OUT["perseveration"] = {}
    for ct in ["sharded", "amnesia"]:
        stats = defaultdict(lambda: [0, 0])
        for r in base:
            if r["_ct"] != ct or r.get("is_correct"):
                continue
            ans = [norm(a) for a in answers_of(r) if norm(a)]
            if len(ans) < 2:
                continue
            s = stats[r["assistant_model"]]
            s[0] += 1
            if ans[-1] in ans[:-1]:
                s[1] += 1
        for m, (n, p) in sorted(stats.items()):
            if n >= 10:
                OUT["perseveration"][f"{ct}|{m}"] = (100.0 * p / n, n)
                print(f"  {ct:8s} {m:28s} {100.0*p/n:5.1f}%  (n={n})")

    print("\n== premature attempts per conversation ==")
    OUT["attempt_rates"] = {}
    for m in models_present:
        allc = allA = failc = failA = 0
        for r in base:
            if r["_ct"] != "sharded" or r["assistant_model"] != m:
                continue
            labs = labels_of(r)
            prem = max(0, sum(1 for l in labs if l == "answer_attempt") - 1)
            allc += 1; allA += prem
            if not r.get("is_correct"):
                failc += 1; failA += prem
        if allc:
            OUT["attempt_rates"][m] = {"all": allA / allc, "failed": failA / max(failc, 1),
                                       "n_all": allc, "n_failed": failc}
            print(f"  {m:28s} all={allA/allc:.2f}  failed-only={failA/max(failc,1):.2f}")

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats_results.json"), "w") as f:
        json.dump(OUT, f, indent=1)
    print("\nsaved -> stats_results.json")

if __name__ == "__main__":
    main()
