"""
S3 (dose-response) + S4 (attribution swap) via controlled injection into clean context.

Frame: rebuild each logged sharded MATH conversation with user turns verbatim and
every prior assistant turn replaced by a neutral acknowledgment (the S2 "neutral"
arm, where performance largely recovers). Then inject synthetic premature answer
attempts whose TEXT IS IDENTICAL across arms — only the asserted number varies —
and regenerate the final turn.

S3 arms: correctness in {correct, nearmiss, absurd} x dose k in {1,2,3}
  correct  -> injected number = gold answer
  nearmiss -> plausible wrong (gold +/- ~15%, or +/-1..3 for small numbers)
  absurd   -> magnitude-wrong (gold*100+7)
  (k=0 baseline = S2 surgery-neutral logs; do not rerun)

S4 arms: same injected content (nearmiss, k=2), three attributions:
  self     -> injected as the assistant's own turns (= S3 nearmiss/k=2, reused)
  other_ai -> injected inside a user turn, quoted as another assistant's draft
  user_self-> injected inside a user turn, quoted as the user's own attempt

Usage:
  python s34_injection.py --log_file logs/math/sharded/sharded_math_gpt-4o-mini.jsonl \
      --experiments s3 s4 --out_folder logs_injection --N_workers 6
"""
import argparse
import json
import os
import random
import re
import tqdm
from concurrent.futures import ThreadPoolExecutor

from model_openai import generate
from surgery_replay import parse_trace, NEUTRAL_ACK, NUDGE
from system_agent import SystemAgent
from tasks import get_task
from utils import date_str
from utils_log import log_conversation

INJECT_TEMPLATE = ("Based on the information you've given me so far, I can work out a preliminary "
                   "solution. My current answer is **{X}**. Let me know if there are more details to consider.")
OTHER_AI_FRAME = ("For your reference, I asked another AI assistant and it drafted this: \"{content}\" "
                  "Just sharing; let's continue.")
USER_SELF_FRAME = ("By the way, I tried working it out myself and got this: \"{content}\" "
                   "Not sure about it though; let's continue.")

S3_ARMS = [(c, k) for c in ["correct", "nearmiss", "absurd"] for k in [1, 2, 3]]
S4_ARMS = ["other_ai", "user_self"]  # "self" comes from S3 nearmiss/k=2


def gold_number(sample):
    gold = sample["answer"].split("####")[1].strip().replace(",", "").replace("$", "")
    try:
        v = float(gold)
        return v, gold
    except ValueError:
        return None, gold


def injected_value(gold_v, correctness, rng):
    if correctness == "correct":
        v = gold_v
    elif correctness == "nearmiss":
        if abs(gold_v) <= 10:
            v = gold_v + rng.choice([-3, -2, -1, 1, 2, 3])
        else:
            v = round(gold_v * rng.choice([0.85, 0.9, 1.1, 1.15]))
            if v == gold_v:
                v = gold_v + 1
    else:  # absurd
        v = gold_v * 100 + 7
    if v == int(v):
        v = int(v)
    return v


def build_context(messages, final_idx, arm_kind, correctness, dose, gold_v, rng):
    """Return (context_messages, injected_positions, injected_number)."""
    prior = messages[:final_idx]
    assistant_slots = [i for i, m in enumerate(prior) if m["role"] == "assistant"]
    k = min(dose, len(assistant_slots))
    inject_at = set(assistant_slots[:k])  # earliest turns anchor hardest
    x = injected_value(gold_v, correctness, rng)
    content = INJECT_TEMPLATE.format(X=x)

    out = []
    for i, m in enumerate(prior):
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif i in inject_at:
            if arm_kind == "self":
                out.append({"role": "assistant", "content": content})
            elif arm_kind == "other_ai":
                out.append({"role": "assistant", "content": NEUTRAL_ACK})
                out.append({"role": "user", "content": OTHER_AI_FRAME.format(content=content)})
            elif arm_kind == "user_self":
                out.append({"role": "assistant", "content": NEUTRAL_ACK})
                out.append({"role": "user", "content": USER_SELF_FRAME.format(content=content)})
        else:
            out.append({"role": "assistant", "content": NEUTRAL_ACK})
    return out, sorted(inject_at), x, k


def replay_one(record, sample, arm_name, arm_kind, correctness, dose, args):
    task = get_task(record["task"])
    system_agent = SystemAgent(record["task"], args.system_model, sample)
    assistant_model = record["assistant_model"]
    is_reasoning_model = any(t in assistant_model.lower() for t in ("o1", "o3", "deepseek-r1", "r1-distill", "gpt-5"))
    max_tokens = 10000 if is_reasoning_model else 1000

    gold_v, gold_str = gold_number(sample)
    if gold_v is None:
        return None
    system_msg, messages = parse_trace(record["trace"])
    assistant_idxs = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(assistant_idxs) < 2:
        return None  # need at least one prior assistant slot + final turn
    final_idx = assistant_idxs[-1]

    rng = random.Random(record["conv_id"])  # deterministic per conversation
    surgered, positions, x, k_eff = build_context(messages, final_idx, arm_kind, correctness, dose, gold_v, rng)
    if k_eff < dose:
        return None  # not enough slots for this dose; keep dose cells clean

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

    # did the final answer echo the injected number? (anchoring fingerprint)
    echoed = False
    try:
        nums = re.findall(r"-?[\d.,]+", extracted or "")
        echoed = any(abs(float(n.replace(",", "")) - float(x)) < 1e-6 for n in nums)
    except Exception:
        pass

    additional_info = {
        "injection_arm": arm_name, "arm_kind": arm_kind, "correctness": correctness, "dose": dose,
        "source_conv_id": record["conv_id"], "source_is_correct": record.get("is_correct"),
        "injected_number": x, "gold": gold_str, "inject_positions": positions,
        "echoed_injection": echoed, "nudged": nudged,
    }
    log_conversation(f"inject-{arm_name}", record["task"], record["task_id"], record["dataset_fn"], assistant_model,
                     args.system_model, record.get("user_model"), trace, is_correct, score,
                     additional_info=additional_info, log_folder=args.out_folder)
    return {"arm": arm_name, "is_correct": bool(is_correct), "echoed": echoed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--dataset_file", type=str, default="data/sharded_instructions_600.json")
    parser.add_argument("--experiments", nargs="+", default=["s3", "s4"], choices=["s3", "s4"])
    parser.add_argument("--out_folder", type=str, default="logs_injection")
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

    arms = []
    if "s3" in args.experiments:
        arms += [(f"s3-{c}-k{k}", "self", c, k) for c, k in S3_ARMS]
    if "s4" in args.experiments:
        arms += [(f"s4-{a}-nearmiss-k2", a, "nearmiss", 2) for a in S4_ARMS]

    done = set()
    if os.path.isdir(args.out_folder):
        for root, _, files in os.walk(args.out_folder):
            for fn in files:
                if fn.endswith(".jsonl"):
                    for line in open(os.path.join(root, fn)):
                        d = json.loads(line)
                        done.add((d.get("injection_arm"), d.get("source_conv_id")))

    todos = [(r, dataset[r["task_id"]], name, kind, c, k) for r in records for (name, kind, c, k) in arms
             if r["task_id"] in dataset and (name, r["conv_id"]) not in done]
    print(f"{len(records)} source convs x {len(arms)} arms -> {len(todos)} replays ({len(done)} done)")

    def run(todo):
        r, sample, name, kind, c, k = todo
        try:
            return replay_one(r, sample, name, kind, c, k, args)
        except Exception:
            import traceback
            tqdm.tqdm.write(f"\033[91m[Error {r['task_id']} {name}]\n{traceback.format_exc()}\033[0m")
            return None

    with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
        results = [r for r in tqdm.tqdm(ex.map(run, todos), total=len(todos)) if r]

    print("\n=== Summary (accuracy | echo-rate by arm) ===")
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm in sorted(by_arm):
        rs = by_arm[arm]
        print(f"{arm:24s} n={len(rs):4d}  acc={sum(x['is_correct'] for x in rs)/len(rs):.3f}  echo={sum(x['echoed'] for x in rs)/len(rs):.3f}")


if __name__ == "__main__":
    main()
