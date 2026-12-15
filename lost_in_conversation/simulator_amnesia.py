"""
S5: Selective Amnesia — a zero-training online policy for multi-turn conversations.

Identical to the sharded simulator except for one intervention: when constructing
the context for each assistant generation, the assistant's OWN prior turns that
were classified as answer attempts (by the simulator's per-turn system
verification, same as vanilla) are collapsed into a one-line placeholder. All
user turns and the assistant's clarification/discussion turns stay verbatim.

The trace keeps the original responses (the user-visible transcript is
unchanged); folding only affects what the model conditions on — exactly the
deployment story: UI transcript and model context are decoupled.
"""
import random

from utils import print_colored, date_str
from utils_log import log_conversation
from system_agent import SystemAgent
from model_openai import generate
from user_agent import UserAgent
from tasks import get_task

FOLD_TEXT = ("(I sketched a preliminary attempt earlier, but I will hold off and rewrite "
             "the final answer once all the information is available.)")


class ConversationSimulatorAmnesia:
    def __init__(self, sample, assistant_model="gpt-4o-mini", system_model="gpt-4o-mini", user_model="gpt-4o-mini", assistant_temperature=1.0, user_temperature=1.0, dataset_fn=None, log_folder="logs"):
        self.task_name = sample["task"]
        self.task = get_task(self.task_name)
        self.dataset_fn = dataset_fn
        self.sample = sample
        self.assistant_model = assistant_model
        self.system_model = system_model
        self.user_model = user_model
        self.user_agent = UserAgent(self.task, user_model)
        self.system_agent = SystemAgent(self.task_name, system_model, self.sample)
        self.log_folder = log_folder
        self.system_message = self.task.generate_system_prompt(self.sample)
        self.assistant_temperature = assistant_temperature
        self.user_temperature = user_temperature
        self.trace = [{"role": "system", "content": self.system_message, "timestamp": date_str()}]

    def folded_conversation(self):
        """Chat view with prior answer-attempt assistant turns collapsed to FOLD_TEXT."""
        msgs = []
        pending_assistant_idx = None  # index into msgs of the most recent assistant message
        for entry in self.trace:
            role = entry["role"]
            if role in ("system", "user"):
                msgs.append({"role": role, "content": entry["content"]})
            elif role == "assistant":
                msgs.append({"role": "assistant", "content": entry["content"]})
                pending_assistant_idx = len(msgs) - 1
            elif role == "log":
                c = entry["content"]
                if isinstance(c, dict) and c.get("type") == "system-verification" and pending_assistant_idx is not None:
                    if c["response"].get("response_type") == "answer_attempt":
                        msgs[pending_assistant_idx]["content"] = FOLD_TEXT
                    pending_assistant_idx = None
        return msgs

    def run(self, verbose=False, save_log=True):
        is_reasoning_model = any(t in self.assistant_model.lower() for t in ("o1", "o3", "deepseek-r1", "r1-distill", "gpt-5", "grok"))
        max_assistant_tokens = 10000 if is_reasoning_model else 1000
        is_completed, is_correct, score = False, False, None
        shards = self.sample["shards"]

        while not is_completed:
            revealed = set(m["content"]["shard_id"] for m in self.trace if m["role"] == "log" and m["content"].get("type") == "shard_revealed")
            if len(revealed) == len(shards):
                break

            user_response, shard_id, cost_usd = self.user_agent.generate_response(self.trace, self.sample, temperature=self.user_temperature)
            self.trace.append({"role": "user", "content": user_response, "timestamp": date_str(), "cost_usd": cost_usd})
            if shard_id != -1:
                self.trace.append({"role": "log", "content": {"type": "shard_revealed", "shard_id": shard_id}, "timestamp": date_str()})
            if verbose:
                print_colored(f"[user] {user_response}", "green")

            # THE intervention: condition on the folded view instead of raw history
            resp = generate(self.folded_conversation(), model=self.assistant_model, temperature=self.assistant_temperature, return_metadata=True, max_tokens=max_assistant_tokens)
            self.trace.append({"role": "assistant", "content": resp["message"], "timestamp": date_str(), "cost_usd": resp["total_usd"]})
            if verbose:
                print_colored(f"[assistant] {resp['message']}", "red")

            verification, vcost = self.system_agent.verify_system_response(self.trace)
            self.trace.append({"role": "log", "content": {"type": "system-verification", "response": verification}, "timestamp": date_str(), "cost_usd": vcost})

            if verification["response_type"] == "answer_attempt":
                extracted = self.system_agent.extract_answer(self.trace)
                evaluation = self.task.evaluator_function(extracted, self.sample)
                is_correct = evaluation.get("is_correct", None)
                score = evaluation.get("score", None)
                if score == 1.0 and not is_correct:
                    is_correct = True
                self.trace.append({"role": "log", "content": {"type": "answer-evaluation", "exact_answer": extracted, "is_correct": is_correct, "score": score, "evaluation_return": evaluation}, "timestamp": date_str()})
                if verbose:
                    print_colored(f"[log] eval: {extracted} correct={is_correct}", "blue")
                if is_correct:
                    is_completed = True
                    self.trace.append({"role": "log", "content": {"type": "conversation-completed", "is_correct": is_correct}, "timestamp": date_str()})

        if save_log:
            log_conversation("amnesia", self.task.get_task_name(), self.sample["task_id"], self.dataset_fn, self.assistant_model, self.system_model, self.user_model, self.trace, is_correct, score, log_folder=self.log_folder)
        return is_correct, score


if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="math")
    parser.add_argument("--assistant_model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()
    data = [d for d in json.load(open("data/sharded_instructions_600.json")) if d["task"] == args.task]
    sim = ConversationSimulatorAmnesia(random.choice(data), assistant_model=args.assistant_model, dataset_fn="data/sharded_instructions_600.json")
    sim.run(verbose=True, save_log=False)
