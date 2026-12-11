"""RoboCasa365 task-set eval client for GR00T N1.7.

Runs in the simulator environment against a running gr00t/eval/run_gr00t_server.py. For each task in
the task set it rolls out n_episodes with the task's registry horizon and writes
<out>/evals/<split>/<task>/stats.json. Tasks that already have stats.json are skipped, so a
rerun resumes.
"""
import argparse
import json
import os
import traceback

import numpy as np
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon

from gr00t.eval.rollout_policy import run_gr00t_sim_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--task_set", nargs="+", default=["target50"])
    ap.add_argument("--split", choices=["pretrain", "target"], required=True)
    ap.add_argument("--n_episodes", type=int, default=30)
    ap.add_argument("--n_envs", type=int, default=5)
    ap.add_argument("--n_action_steps", type=int, default=8)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_tasks", type=int, default=0, help="smoke testing: only the first N tasks")
    ap.add_argument("--tasks", nargs="*", default=None, help="only these tasks")
    ap.add_argument("--shard", default="0/1", help="i/n: only every n-th task starting at i (parallel jobs)")
    args = ap.parse_args()

    tasks = sorted({t for ts in args.task_set for t in TASK_SET_REGISTRY[ts]})
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    if args.tasks:
        tasks = [t for t in tasks if t in set(args.tasks)]
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    tasks = tasks[shard_i::shard_n]
    print(f"[eval-n17] {len(tasks)} tasks, split={args.split}, n_episodes={args.n_episodes}", flush=True)

    for task in tasks:
        task_dir = os.path.join(args.out_dir, "evals", args.split, task)
        stats_path = os.path.join(task_dir, "stats.json")
        if os.path.exists(stats_path):
            print(f"[eval-n17] {task}: stats exist, skipping", flush=True)
            continue
        os.makedirs(task_dir, exist_ok=True)
        horizon = get_task_horizon(task)
        print(f"[eval-n17] running {task} (horizon {horizon})", flush=True)
        try:
            results = run_gr00t_sim_policy(
                env_name=f"robocasa365_panda_omron/{task}_PandaOmron_Env",
                n_episodes=args.n_episodes,
                max_episode_steps=horizon,
                policy_client_host=args.host,
                policy_client_port=args.port,
                n_envs=args.n_envs,
                n_action_steps=args.n_action_steps,
                video_dir=task_dir,
                robocasa_split=args.split,
            )
        except Exception:
            print(f"[eval-n17] EXCEPTION in {task}", flush=True)
            traceback.print_exc()
            continue
        successes = [bool(s) for s in results[1]]
        stats = {"num_episodes": len(successes), "success_rate": float(np.mean(successes))}
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=4)
        print(f"[eval-n17] {task}: {stats}", flush=True)

    done = []
    for task in tasks:
        p = os.path.join(args.out_dir, "evals", args.split, task, "stats.json")
        if os.path.exists(p):
            done.append(json.load(open(p))["success_rate"])
    print(f"[eval-n17] SUMMARY tasks_done={len(done)}/{len(tasks)} "
          f"mean_success={np.mean(done) if done else float('nan'):.4f}", flush=True)
    raise SystemExit(0 if len(done) == len(tasks) else 1)


# Envs run in spawned subprocesses that re-import this file; without the guard each one
# would start its own eval.
if __name__ == "__main__":
    main()
