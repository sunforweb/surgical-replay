"""
S5 runner: Selective Amnesia (live) + RECAP baseline (replay), with resume.

  python run_s5.py --experiments amnesia recap --tasks math database \
      --models qwen2.5-7b-instruct gpt-4o-mini --N_amnesia 2 --N_workers 8
"""
import argparse
import json
import os
import tqdm
from concurrent.futures import ThreadPoolExecutor

import simulator_recap
from simulator_amnesia import ConversationSimulatorAmnesia
from utils_log import get_run_counts, log_conversation

# repo's RecapSimulator logs without log_folder (writes to a literal None/ dir); pin it to logs/
_orig_log_conversation = log_conversation
simulator_recap.log_conversation = lambda *a, **k: _orig_log_conversation(*a, **{**k, "log_folder": "logs"})

DATASET_FN = "data/sharded_instructions_600.json"


def amnesia_todos(tasks, models, n_runs, samples_by_task):
    todos = []
    for task in tasks:
        for model in models:
            counts = get_run_counts("amnesia", task, model, DATASET_FN, log_folder="logs")
            for sample in samples_by_task[task]:
                missing = n_runs - counts[sample["task_id"]]
                todos += [("amnesia", task, model, sample)] * max(0, missing)
    return todos


def recap_todos(tasks, models):
    todos = []
    for task in tasks:
        done = set()
        recap_dir = f"logs/{task}/recap-concat"
        if os.path.isdir(recap_dir):
            for fn in os.listdir(recap_dir):
                for line in open(os.path.join(recap_dir, fn)):
                    done.add(json.loads(line).get("source_conv_id"))
        sharded_dir = f"logs/{task}/sharded"
        for fn in os.listdir(sharded_dir):
            for line in open(os.path.join(sharded_dir, fn)):
                log = json.loads(line)
                if log["assistant_model"] in models and log["conv_id"] not in done:
                    todos.append(("recap", task, log["assistant_model"], log))
    return todos


def run_one(todo, args):
    kind, task, model, payload = todo
    try:
        if kind == "amnesia":
            sim = ConversationSimulatorAmnesia(payload, assistant_model=model, system_model=args.system_model,
                                               user_model=args.user_model, dataset_fn=DATASET_FN, log_folder="logs")
            sim.run(verbose=False, save_log=True)
        else:
            simulator_recap.RecapSimulator(task).run_recap_sample(payload, "recap-concat", save_log=True)
        return True
    except Exception:
        import traceback
        tqdm.tqdm.write(f"\033[91m[Error {kind} {task} {model}]\n{traceback.format_exc()}\033[0m")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=["amnesia", "recap"], choices=["amnesia", "recap"])
    parser.add_argument("--tasks", nargs="+", default=["math", "database"])
    parser.add_argument("--models", nargs="+", default=["qwen2.5-7b-instruct", "gpt-4o-mini"])
    parser.add_argument("--N_amnesia", type=int, default=2)
    parser.add_argument("--system_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--user_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--N_workers", type=int, default=8)
    args = parser.parse_args()

    samples_by_task = {}
    data = json.load(open(DATASET_FN))
    for task in args.tasks:
        samples_by_task[task] = [d for d in data if d["task"] == task]

    todos = []
    if "amnesia" in args.experiments:
        todos += amnesia_todos(args.tasks, args.models, args.N_amnesia, samples_by_task)
    if "recap" in args.experiments:
        todos += recap_todos(args.tasks, args.models)
    import random
    random.shuffle(todos)
    print(f"S5 todos: {len(todos)} ({sum(1 for t in todos if t[0]=='amnesia')} amnesia, {sum(1 for t in todos if t[0]=='recap')} recap)")

    with ThreadPoolExecutor(max_workers=args.N_workers) as ex:
        list(tqdm.tqdm(ex.map(lambda t: run_one(t, args), todos), total=len(todos)))


if __name__ == "__main__":
    main()
