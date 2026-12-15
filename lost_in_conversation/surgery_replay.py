"""
S2: inference-time context surgery on logged SHARDED conversations.

For each logged sharded conversation, rebuild the chat context at the point of the
final assistant turn, apply one of five surgical interventions to the assistant-side
history (user-side messages are reused verbatim, so information is held fixed),
regenerate the final assistant response, and re-score it with the task's evaluator.

Arms:
  keep          (a) assistant history untouched      -> resampled SHARDED baseline
  remove_all    (b) drop every prior assistant turn
  neutral       (c) replace every prior assistant turn with a neutral acknowledgment
  keep_clarify  (d) drop prior answer-attempt turns, keep clarification/discussion
  keep_answers  (e) drop prior clarification/discussion turns, keep answer attempts

Per-turn labels come from the simulator's own system-verification log entries
(answer_attempt / clarification / discussion), so no external classifier is needed.

If the regenerated response is not an answer attempt, one nudge turn is appended
("no more information available, give your final answer") and the model is asked
once more; the protocol is identical across arms, so arms stay comparable.
"""
import argparse
import json
import os
import tqdm
from concurrent.futures import ThreadPoolExecutor

from model_openai import generate
from system_agent import SystemAgent
from tasks import get_task
from utils import date_str
from utils_log import log_conversation

ARMS = ["keep", "remove_all", "neutral", "keep_clarify", "keep_answers"]
NEUTRAL_ACK = "Noted, thank you. Please share any additional details when you are ready."
NUDGE = "That is all the information available. Please provide your complete final answer now."


def parse_trace(trace):
    """Split a logged trace into chat messages; label each assistant message with the
    simulator's own turn classification (from the system-verification log entries)."""
    system_msg = None
    messages = []  # [{role, content, label(assistant only)}]
    for entry in trace:
        role = entry["role"]
        if role == "system":
            system_msg = entry["content"]
        elif role in ("user", "assistant"):
            messages.append({"role": role, "content": entry["content"], "label": None})
        elif role == "log":
            c = entry["content"]
            if isinstance(c, dict) and c.get("type") == "system-verification":
                # attach to the most recent assistant message
                for m in reversed(messages):
                    if m["role"] == "assistant":
                        if m["label"] is None:
                            m["label"] = c["response"].get("response_type", "unknown")
                        break
    return system_msg, messages


def apply_surgery(prior_messages, arm):
    """Apply one surgical arm to the assistant turns of the prior context."""
    out = []
    for m in prior_messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
            continue
        label = m["label"] or "unknown"
        if arm == "keep":
            out.append({"role": "assistant", "content": m["content"]})
        elif arm == "remove_all":
            pass
        elif arm == "neutral":
            out.append({"role": "assistant", "content": NEUTRAL_ACK})
        elif arm == "keep_clarify":
            if label != "answer_attempt":
                out.append({"role": "assistant", "content": m["content"]})
        elif arm == "keep_answers":
            if label == "answer_attempt":
                out.append({"role": "assistant", "content": m["content"]})
        else:
            raise ValueError(f"Unknown arm: {arm}")
    return out


def replay_one(record, sample, arm, args):
    task_name = record["task"]
    task = get_task(task_name)
    system_agent = SystemAgent(task_name, args.system_model, sample)
    assistant_model = record["assistant_model"]

    is_reasoning_model = ("o1" in assistant_model or "o3" in assistant_model or "deepseek-r1" in assistant_model.lower() or "r1-distill" in assistant_model.lower() or "gpt-5" in assistant_model or "grok" in assistant_model.lower())
    max_assistant_tokens = 10000 if is_reasoning_model else 1000

    system_msg, messages = parse_trace(record["trace"])
    assistant_idxs = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(assistant_idxs) == 0:
        return None
    final_idx = assistant_idxs[-1]
    prior = messages[:final_idx]  # includes the final user message; excludes final assistant turn

    prior_labels = [m["label"] for m in prior if m["role"] == "assistant"]
    surgered = apply_surgery(prior, arm)

    context = [{"role": "system", "content": system_msg}] + surgered

    # rebuild a simulator-style trace so SystemAgent helpers work on it
    trace = [{"role": "system", "content": system_msg, "timestamp": date_str()}]
    for m in surgered:
        trace.append({"role": m["role"], "content": m["content"], "timestamp": date_str()})

    resp_obj = generate(list(context), model=assistant_model, temperature=args.temperature, return_metadata=True, max_tokens=max_assistant_tokens)
    trace.append({"role": "assistant", "content": resp_obj["message"], "timestamp": date_str(), "cost_usd": resp_obj["total_usd"]})

    verification, _ = system_agent.verify_system_response(trace)
    trace.append({"role": "log", "content": {"type": "system-verification", "response": verification}, "timestamp": date_str()})
    nudged = False
    if verification.get("response_type") != "answer_attempt":
        nudged = True
        trace.append({"role": "user", "content": NUDGE, "timestamp": date_str()})
        resp_obj = generate(
            [{"role": m["role"], "content": m["content"]} for m in trace if m["role"] in ("system", "user", "assistant")],
            model=assistant_model, temperature=args.temperature, return_metadata=True, max_tokens=max_assistant_tokens)
        trace.append({"role": "assistant", "content": resp_obj["message"], "timestamp": date_str(), "cost_usd": resp_obj["total_usd"]})

    extracted = system_agent.extract_answer(trace)
    evaluation = task.evaluator_function(extracted, sample)
    is_correct = evaluation.get("is_correct", None)
    score = evaluation.get("score", None)
    if score == 1.0 and not is_correct:
        is_correct = True
    trace.append({"role": "log", "content": {"type": "answer-evaluation", "exact_answer": extracted, "is_correct": is_correct, "score": score}, "timestamp": date_str()})

    additional_info = {
        "surgery_arm": arm,
        "source_conv_id": record["conv_id"],
        "source_is_correct": record.get("is_correct"),
        "source_score": record.get("score"),
        "n_prior_assistant_turns": len(prior_labels),
        "n_prior_answer_attempts": sum(1 for l in prior_labels if l == "answer_attempt"),
        "prior_labels": prior_labels,
        "nudged": nudged,
    }
    log_conversation(f"surgery-{arm}", task_name, record["task_id"], record["dataset_fn"], assistant_model,
                     args.system_model, record.get("user_model"), trace, is_correct, score,
                     additional_info=additional_info, log_folder=args.out_folder)
    return {"arm": arm, "task_id": record["task_id"], "is_correct": bool(is_correct), "score": score,
            "source_is_correct": record.get("is_correct")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True, help="Path to a sharded_*.jsonl log file")
    parser.add_argument("--dataset_file", type=str, default="data/sharded_instructions_600.json")
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--out_folder", type=str, default="logs_surgery")
    parser.add_argument("--system_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--only_failed", action="store_true", help="Only replay originally-failed conversations")
    parser.add_argument("--limit", type=int, default=0, help="Cap number of source conversations (0 = all)")
    parser.add_argument("--N_workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.dataset_file) as f:
        dataset = {d["task_id"]: d for d in json.load(f)}

    records = []
    with open(args.log_file) as f:
        for line in f:
            r = json.loads(line)
            if args.only_failed and r.get("is_correct"):
                continue
            records.append(r)
    if args.limit:
        records = records[:args.limit]

    # skip work that is already done (same resume convention as run_simulations)
    done = set()
    if os.path.isdir(args.out_folder):
        for root, _, files in os.walk(args.out_folder):
            for fn in files:
                if fn.endswith(".jsonl"):
                    with open(os.path.join(root, fn)) as f:
                        for line in f:
                            d = json.loads(line)
                            done.add((d.get("surgery_arm"), d.get("source_conv_id")))

    todos = [(r, dataset[r["task_id"]], arm) for r in records for arm in args.arms
             if (arm, r["conv_id"]) not in done and r["task_id"] in dataset]
    print(f"{len(records)} source conversations -> {len(todos)} replays to run ({len(done)} already done)")

    def run(todo):
        record, sample, arm = todo
        try:
            return replay_one(record, sample, arm, args)
        except Exception:
            import traceback
            tqdm.tqdm.write(f"\033[91m[Error {record['task_id']} arm={arm}]\n{traceback.format_exc()}\033[0m")
            return None

    with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
        results = list(tqdm.tqdm(ex.map(run, todos), total=len(todos)))

    results = [r for r in results if r]
    print("\n=== Summary (accuracy by arm) ===")
    for arm in args.arms:
        sub = [r for r in results if r["arm"] == arm]
        if not sub:
            continue
        acc = sum(r["is_correct"] for r in sub) / len(sub)
        fail_sub = [r for r in sub if not r["source_is_correct"]]
        rec = sum(r["is_correct"] for r in fail_sub) / len(fail_sub) if fail_sub else float("nan")
        print(f"{arm:13s} n={len(sub):4d}  acc={acc:.3f}  recovery_on_failed={rec:.3f} (n={len(fail_sub)})")


if __name__ == "__main__":
    main()
