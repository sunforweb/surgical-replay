"""
Free log-mining analyses for the paper:
  (A) Perseveration fingerprint: among conversations whose FINAL answer is wrong,
      how often does it exactly repeat an EARLIER attempt's answer? (sharded vs amnesia)
  (B) First-answer timing: replicate the original paper's correlation (early first
      attempt -> worse outcome) in our sharded logs.
  (C) Premature-attempt rate per model, overall and failures-only (reverse-causality control).
"""
import json
import glob
import re
from collections import defaultdict

MODELS = ["gpt-4o-mini", "qwen2.5-7b-instruct", "gpt-4o", "grok-4.5", "deepseek-r1-distill-qwen-32b"]


def norm(ans):
    if ans is None:
        return None
    s = str(ans).strip().lower()
    s = re.sub(r"[,\$\s]", "", s)
    return s or None


def iter_convs(conv_type):
    for fn in glob.glob(f"logs/*/{conv_type}/*.jsonl"):
        task = fn.split("/")[1]
        for line in open(fn):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield task, r


def attempts_of(r):
    """(normalized extracted answer, is_final) list from answer-evaluation log entries."""
    out = []
    for t in r["trace"]:
        if t["role"] == "log" and isinstance(t["content"], dict) and t["content"].get("type") == "answer-evaluation":
            out.append(norm(t["content"].get("exact_answer")))
    return out


def perseveration():
    print("=== (A) Perseveration: wrong final answer repeats an earlier attempt ===")
    for ct in ["sharded", "amnesia"]:
        stats = defaultdict(lambda: [0, 0])  # model -> [n_wrong_final_multi_attempt, n_perseverated]
        for task, r in iter_convs(ct):
            m = r["assistant_model"]
            if m not in MODELS or r.get("is_correct"):
                continue
            ans = [a for a in attempts_of(r) if a]
            if len(ans) < 2:
                continue
            s = stats[m]
            s[0] += 1
            if ans[-1] in ans[:-1]:
                s[1] += 1
        for m, (n, p) in sorted(stats.items()):
            if n >= 10:
                print(f"  {ct:8s} {m:28s} n={n:4d}  perseveration={p/n:.3f}")


def first_answer_timing():
    print("\n=== (B) First-attempt timing vs outcome (sharded) ===")
    buckets = defaultdict(lambda: [0, 0])  # timing quintile -> [n, sum_score]
    for task, r in iter_convs("sharded"):
        if r["assistant_model"] not in MODELS:
            continue
        labels = []
        for t in r["trace"]:
            if t["role"] == "log" and isinstance(t["content"], dict) and t["content"].get("type") == "system-verification":
                labels.append(t["content"]["response"].get("response_type"))
        if not labels or "answer_attempt" not in labels:
            continue
        pos = labels.index("answer_attempt") / max(len(labels) - 1, 1)
        q = min(int(pos * 5), 4)
        buckets[q][0] += 1
        buckets[q][1] += (r["score"] or 0)
    for q in sorted(buckets):
        n, s = buckets[q]
        print(f"  first attempt in quintile {q+1}/5 of conversation: n={n:5d}  avg score={100*s/n:.1f}")


def attempt_rates():
    print("\n=== (C) Premature attempts/conv (all | failures-only) ===")
    for m in MODELS:
        allc, allA, failc, failA = 0, 0, 0, 0
        for task, r in iter_convs("sharded"):
            if r["assistant_model"] != m:
                continue
            labels = [t["content"]["response"].get("response_type") for t in r["trace"]
                      if t["role"] == "log" and isinstance(t["content"], dict) and t["content"].get("type") == "system-verification"]
            prem = max(0, len([l for l in labels if l == "answer_attempt"]) - 1)
            allc += 1; allA += prem
            if not r.get("is_correct"):
                failc += 1; failA += prem
        if allc:
            print(f"  {m:28s} all: {allA/allc:.2f} (n={allc})   failures-only: {failA/max(failc,1):.2f} (n={failc})")


if __name__ == "__main__":
    perseveration()
    first_answer_timing()
    attempt_rates()
