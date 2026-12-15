"""
S2 analysis: per-arm accuracy and recovery-on-failed from surgery replay logs.

Usage: python analysis_s2.py --log_folder logs_surgery [--tasks math code]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

ARM_ORDER = ["keep", "remove_all", "neutral", "keep_clarify", "keep_answers"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_folder", type=str, default="logs_surgery")
    parser.add_argument("--tasks", nargs="+", default=["math", "code", "database"])
    args = parser.parse_args()

    # (model, task, arm) -> [n, n_correct, n_failed_src, n_recovered]
    stats = defaultdict(lambda: [0, 0, 0, 0])
    for task in args.tasks:
        for fn in glob.glob(os.path.join(args.log_folder, task, "*", "*.jsonl")):
            for line in open(fn):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (r["assistant_model"], r["task"], r["surgery_arm"])
                s = stats[key]
                s[0] += 1
                s[1] += 1 if r["is_correct"] else 0
                if not r["source_is_correct"]:
                    s[2] += 1
                    s[3] += 1 if r["is_correct"] else 0

    models = sorted(set(k[0] for k in stats))
    tasks = sorted(set(k[1] for k in stats))
    for model in models:
        for task in tasks:
            if (model, task, "keep") not in stats and not any((model, task, a) in stats for a in ARM_ORDER):
                continue
            print(f"\n=== {model} / {task} ===")
            print(f"{'arm':14s} {'n':>5s} {'acc':>7s} {'recovery_on_failed':>22s}")
            for arm in ARM_ORDER:
                if (model, task, arm) not in stats:
                    continue
                n, c, nf, rec = stats[(model, task, arm)]
                print(f"{arm:14s} {n:5d} {c/n:7.3f} {rec:>8d}/{nf:<4d} = {rec/max(nf,1):.3f}")


if __name__ == "__main__":
    main()
