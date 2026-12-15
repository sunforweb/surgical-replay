"""
S1 analysis: FULL vs CONCAT vs SHARDED accuracy per model x task, plus the paper's
aptitude/unreliability decomposition (percentile-based, Laban et al. Sec 4).

Usage:
  python analysis_s1.py --log_folder logs --tasks math code
  (works on the local synced copy too: --log_folder runs/logs)
"""
import argparse
import json
import os
from collections import defaultdict


def load_scores(log_folder, tasks):
    """-> {(model, task, conv_type): {task_id: [scores across runs]}}"""
    data = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        task_dir = os.path.join(log_folder, task)
        if not os.path.isdir(task_dir):
            continue
        for conv_type in os.listdir(task_dir):
            conv_dir = os.path.join(task_dir, conv_type)
            for fn in os.listdir(conv_dir):
                if not fn.endswith(".jsonl"):
                    continue
                with open(os.path.join(conv_dir, fn)) as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        score = r.get("score")
                        if score is None:
                            score = 1.0 if r.get("is_correct") else 0.0
                        data[(r["assistant_model"], r["task"], r["conv_type"])][r["task_id"]].append(float(score))
    return data


def percentile(values, p):
    if not values:
        return float("nan")
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(values) - 1)
    return values[f] + (values[c] - values[f]) * (k - f)


def summarize(data):
    rows = []
    for (model, task, conv_type), per_sample in sorted(data.items()):
        # per-sample average score (in 0-100)
        sample_means = [100 * sum(v) / len(v) for v in per_sample.values()]
        avg = sum(sample_means) / len(sample_means)
        # paper-style decomposition over per-sample score distributions
        aptitude = percentile(sample_means, 90)
        unreliability = percentile(sample_means, 90) - percentile(sample_means, 10)
        n_runs = sum(len(v) for v in per_sample.values())
        rows.append({"model": model, "task": task, "conv_type": conv_type, "avg": avg,
                     "aptitude": aptitude, "unreliability": unreliability,
                     "n_samples": len(per_sample), "n_runs": n_runs})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_folder", type=str, default="logs")
    parser.add_argument("--tasks", nargs="+", default=["math", "code", "database"])
    args = parser.parse_args()

    rows = summarize(load_scores(args.log_folder, args.tasks))
    if not rows:
        print("No logs found.")
        return

    print(f"{'model':28s} {'task':10s} {'conv_type':10s} {'avg':>6s} {'apt':>6s} {'unrel':>6s} {'n_samp':>6s} {'n_runs':>6s}")
    for r in rows:
        print(f"{r['model']:28s} {r['task']:10s} {r['conv_type']:10s} {r['avg']:6.1f} {r['aptitude']:6.1f} {r['unreliability']:6.1f} {r['n_samples']:6d} {r['n_runs']:6d}")

    # degradation summary: sharded vs full per model x task
    by_key = {(r["model"], r["task"], r["conv_type"]): r for r in rows}
    print("\n=== Degradation (SHARDED vs FULL) ===")
    for (model, task, ct), r in sorted(by_key.items()):
        if ct != "full":
            continue
        sh = by_key.get((model, task, "sharded"))
        cc = by_key.get((model, task, "concat"))
        if sh:
            drop = sh["avg"] - r["avg"]
            rel = 100 * drop / r["avg"] if r["avg"] else float("nan")
            cc_str = f" concat={cc['avg']:.1f}" if cc else ""
            print(f"{model:28s} {task:10s} full={r['avg']:.1f}{cc_str} sharded={sh['avg']:.1f}  drop={drop:+.1f} ({rel:+.0f}%)")


if __name__ == "__main__":
    main()
