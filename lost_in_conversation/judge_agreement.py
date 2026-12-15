"""
Inter-judge agreement check for turn classification (answer_attempt vs clarification
vs discussion). Samples assistant turns from sharded logs, re-classifies them with a
second judge model, and reports agreement against the stored gpt-4o-mini labels.

  python judge_agreement.py --second_judge gpt-4.1-mini --n 300 --N_workers 6
"""
import argparse
import json
import glob
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import tqdm

from system_agent import SystemAgent

random.seed(7)


def collect_samples(n):
    dataset = {d["task_id"]: d for d in json.load(open("data/sharded_instructions_600.json"))}
    pool = []
    for fn in glob.glob("logs/*/sharded/*.jsonl"):
        for line in open(fn):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["task_id"] not in dataset or r["task"] not in ("math", "code", "database"):
                continue
            # index of each assistant entry and its following verification label
            trace = r["trace"]
            for i, t in enumerate(trace):
                if t["role"] != "assistant":
                    continue
                label = None
                for t2 in trace[i + 1:]:
                    if t2["role"] == "log" and isinstance(t2["content"], dict) and t2["content"].get("type") == "system-verification":
                        label = t2["content"]["response"].get("response_type")
                        break
                    if t2["role"] == "assistant":
                        break
                if label in ("answer_attempt", "clarification", "discussion"):
                    pool.append((r["task"], r["task_id"], trace[:i + 1], label))
    random.shuffle(pool)
    return pool[:n], dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--second_judge", type=str, default="gpt-4.1-mini")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--N_workers", type=int, default=6)
    args = parser.parse_args()

    samples, dataset = collect_samples(args.n)
    print(f"sampled {len(samples)} labeled assistant turns")

    def judge(item):
        task, task_id, prefix, orig = item
        try:
            agent = SystemAgent(task, args.second_judge, dataset[task_id])
            resp, _ = agent.verify_system_response(prefix)
            return orig, resp.get("response_type", "unknown")
        except Exception as e:
            return orig, f"error"

    with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
        results = list(tqdm.tqdm(ex.map(judge, samples), total=len(samples)))

    results = [(a, b) for a, b in results if b != "error"]
    agree = sum(1 for a, b in results if a == b)
    # binary agreement on the label that matters for surgery: attempt vs not
    bin_agree = sum(1 for a, b in results if (a == "answer_attempt") == (b == "answer_attempt"))
    print(f"\nn={len(results)}  exact agreement={agree/len(results):.3f}  attempt-vs-not agreement={bin_agree/len(results):.3f}")
    print("confusion (orig -> second):", Counter(results))


if __name__ == "__main__":
    main()
