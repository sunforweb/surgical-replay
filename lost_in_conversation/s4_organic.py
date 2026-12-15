"""
S4-organic: attribution swap using the model's REAL premature answer attempts.

For each logged sharded conversation that contains at least one organic premature
answer attempt, rebuild the context with user turns verbatim and non-attempt
assistant turns replaced by a neutral acknowledgment. The organic attempt texts
(taken verbatim from the conversation) are then presented under three attributions:

  self      -> as the assistant's own turns (at their original positions)
  other_ai  -> quoted inside a user turn: "another assistant drafted this..."
  user_self -> quoted inside a user turn: "I tried working it out myself..."

Content is identical across arms; only the attributed source differs. The final
turn is regenerated and scored. If organic content shows attribution effects that
template content (S3/S4-template, all-null) did not, role anchoring operates on
reasoning-rich content; if all three arms match, contamination is attribution-
invariant and purely contextual.

Usage:
  python s4_organic.py --log_file logs/math/sharded/sharded_math_gpt-4o-mini.jsonl \
      --out_folder logs_s4_organic --N_workers 6
"""
import argparse
import json
import os
import tqdm
from concurrent.futures import ThreadPoolExecutor

from model_openai import generate
from surgery_replay import parse_trace, NEUTRAL_ACK, NUDGE
from s34_injection import OTHER_AI_FRAME, USER_SELF_FRAME
from system_agent import SystemAgent
from tasks import get_task
from utils import date_str
from utils_log import log_conversation

ARMS = ["self", "other_ai", "user_self"]


def build_context(messages, final_idx, arm):
    prior = messages[:final_idx]
    out, n_attempts = [], 0
    for m in prior:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
            continue
        if m["label"] == "answer_attempt":
            n_attempts += 1
            if arm == "self":
                out.append({"role": "assistant", "content": m["content"]})
            elif arm == "other_ai":
                out.append({"role": "assistant", "content": NEUTRAL_ACK})
                out.append({"role": "user", "content": OTHER_AI_FRAME.format(content=m["content"])})
            elif arm == "user_self":
                out.append({"role": "assistant", "content": NEUTRAL_ACK})
                out.append({"role": "user", "content": USER_SELF_FRAME.format(content=m["content"])})
        else:
            out.append({"role": "assistant", "content": NEUTRAL_ACK})
    return out, n_attempts


def replay_one(record, sample, arm, args):
    task = get_task(record["task"])
    system_agent = SystemAgent(record["task"], args.system_model, sample)
    assistant_model = record["assistant_model"]
    is_reasoning_model = any(t in assistant_model.lower() for t in ("o1", "o3", "deepseek-r1", "r1-distill", "gpt-5", "grok"))
    max_tokens = 10000 if is_reasoning_model else 1000

    system_msg, messages = parse_trace(record["trace"])
    assistant_idxs = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(assistant_idxs) < 2:
        return None
    final_idx = assistant_idxs[-1]
    surgered, n_attempts = build_context(messages, final_idx, arm)
    if n_attempts == 0:
        return None  # no organic poison to attribute

    trace = [{"role": "system", "content": system_msg, "timestamp": date_str()}]
    for m in surgered:
        trace.append({"role": m["role"], "content": m["content"], "timestamp": date_str()})
    context = [{"role": "system", "content": system_msg}] + [{"role": m["role"], "content": m["content"]} for m in surgered]

    resp = generate(list(context), model=assistant_model, temperature=args.temperature, return_metadata=True, max_tokens=max_tokens)
    trace.append({"role": "assistant", "content": resp["message"], "timestamp": date_str(), "cost_usd": resp["total_usd"]})

    verification, _ = system_agent.verify_system_response(trace)
    trace.append({"role": "log", "content": {"type": "system-verification", "response": verification}, "timestamp": date_str()})
    nudged = False
    if verification.get("response_type") != "answer_attempt":
        nudged = True
        trace.append({"role": "user", "content": NUDGE, "timestamp": date_str()})
        resp = generate([{"role": m["role"], "content": m["content"]} for m in trace if m["role"] in ("system", "user", "assistant")],
                        model=assistant_model, temperature=args.temperature, return_metadata=True, max_tokens=max_tokens)
        trace.append({"role": "assistant", "content": resp["message"], "timestamp": date_str(), "cost_usd": resp["total_usd"]})

    extracted = system_agent.extract_answer(trace)
    evaluation = task.evaluator_function(extracted, sample)
    is_correct = evaluation.get("is_correct", None)
    score = evaluation.get("score", None)
    if score == 1.0 and not is_correct:
        is_correct = True
    trace.append({"role": "log", "content": {"type": "answer-evaluation", "exact_answer": extracted, "is_correct": is_correct, "score": score}, "timestamp": date_str()})

    additional_info = {
        "s4_arm": arm, "source_conv_id": record["conv_id"], "source_is_correct": record.get("is_correct"),
        "n_organic_attempts": n_attempts, "nudged": nudged,
    }
    log_conversation(f"s4org-{arm}", record["task"], record["task_id"], record["dataset_fn"], assistant_model,
                     args.system_model, record.get("user_model"), trace, is_correct, score,
                     additional_info=additional_info, log_folder=args.out_folder)
    return {"arm": arm, "is_correct": bool(is_correct), "src_ok": record.get("is_correct"), "k": n_attempts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--dataset_file", type=str, default="data/sharded_instructions_600.json")
    parser.add_argument("--out_folder", type=str, default="logs_s4_organic")
    parser.add_argument("--system_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--N_workers", type=int, default=6)
    args = parser.parse_args()

    with open(args.dataset_file) as f:
        dataset = {d["task_id"]: d for d in json.load(f)}
    records = [json.loads(l) for l in open(args.log_file)]
    if args.limit:
        records = records[:args.limit]

    done = set()
    if os.path.isdir(args.out_folder):
        for root, _, files in os.walk(args.out_folder):
            for fn in files:
                if fn.endswith(".jsonl"):
                    for line in open(os.path.join(root, fn)):
                        d = json.loads(line)
                        done.add((d.get("s4_arm"), d.get("source_conv_id")))

    todos = [(r, dataset[r["task_id"]], arm) for r in records for arm in ARMS
             if r["task_id"] in dataset and (arm, r["conv_id"]) not in done]
    print(f"{len(records)} source convs -> {len(todos)} replays ({len(done)} done)")

    def run(todo):
        r, sample, arm = todo
        try:
            return replay_one(r, sample, arm, args)
        except Exception:
            import traceback
            tqdm.tqdm.write(f"\033[91m[Error {r['task_id']} {arm}]\n{traceback.format_exc()}\033[0m")
            return None

    with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
        results = [r for r in tqdm.tqdm(ex.map(run, todos), total=len(todos)) if r]

    print("\n=== S4-organic summary ===")
    for arm in ARMS:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        fail = [r for r in rs if not r["src_ok"]]
        print(f"{arm:10s} n={len(rs):4d} acc={sum(r['is_correct'] for r in rs)/len(rs):.3f} "
              f"recovery_on_failed={sum(r['is_correct'] for r in fail)}/{len(fail)}")


if __name__ == "__main__":
    main()
