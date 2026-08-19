#!/usr/bin/env python3
"""
demo_parallel.py — Parallel episode orchestrator for CLARO.

Launches N workers, each running a subset of episodes via demo.py.
All workers share the same rollout directory. Results are merged post-hoc.

Usage:
    BLENDER=$HOME/blender/blender DISPLAY=:100 CUDA_VISIBLE_DEVICES=0 \
    python demo_parallel.py \
        --n_workers 6 \
        --model_name gcp/google/gemini-3.1-pro-preview \
        --n_episodes 50 \
        --seed 42
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Episode assignment
# ---------------------------------------------------------------------------

def assign_episodes(n_episodes: int, n_workers: int) -> list:
    """Round-robin episode assignment."""
    assignments = [[] for _ in range(n_workers)]
    for ep in range(n_episodes):
        assignments[ep % n_workers].append(ep)
    return assignments


# ---------------------------------------------------------------------------
# Worker launch
# ---------------------------------------------------------------------------

def build_worker_cmd(args, worker_id: int, episodes: list,
                     worker_dir: str) -> list:
    """Build the command to launch a demo.py worker subprocess."""
    conda_python = os.path.expanduser(
        "~/.conda/envs/agentic_mqa/bin/python")
    if os.path.exists(conda_python):
        python_exe = conda_python
    else:
        python_exe = sys.executable

    cmd = [
        python_exe, "demo.py",
        "--method", args.method,
        "--model_name", args.model_name,
        "--n_episodes", str(args.n_episodes),
        "--seed", str(args.seed),
        "--n_objects", str(args.n_objects),
        "--pointing_model", args.pointing_model,
        "--pointing_vlm_model", args.pointing_vlm_model,
        "--renderer", args.renderer,
        "--lighting_mode", args.lighting_mode,
        "--vis", str(args.vis),
        "--max_actions", str(args.max_actions),
        "--random_table_texture", str(args.random_table_texture),
        "--use_planes", str(args.use_planes),
        "--num_pc_points", str(args.num_pc_points),
        "--two_pass_spawn", str(args.two_pass_spawn),
        "--segmentation_model", args.segmentation_model,
    ]
    if args.diverse_prompts:
        cmd.append("--diverse_prompts")
    if args.clutter_level:
        cmd.extend(["--clutter_level", args.clutter_level])
    cmd.extend(["--occlusion_threshold", str(args.occlusion_threshold)])
    cmd.extend(["--save_blend_anim", str(args.save_blend_anim)])
    if args.ablation:
        cmd.extend(["--ablation", args.ablation])
    cmd.extend([
        # Parallel-specific
        "--output_dir", worker_dir,
        "--worker_id", str(worker_id),
        "--blender_port", str(12000 + worker_id),
        "--episodes", ",".join(str(e) for e in episodes),
        "--max_eps_per_subprocess", str(args.max_eps_per_subprocess),
    ])
    if args.annotations:
        cmd.extend(["--annotations", args.annotations])
    if args.graspgen_config:
        cmd.extend(["--graspgen_config", args.graspgen_config])
    return cmd


def launch_workers(args, assignments: list, save_dir: str) -> list:
    """Launch worker subprocesses."""
    workers = []
    base_env = os.environ.copy()
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"

    n_gpus = max(1, int(args.n_gpus))

    for wid, episodes in enumerate(assignments):
        if not episodes:
            continue
        worker_dir = os.path.join(save_dir, f"worker_{wid}")
        os.makedirs(worker_dir, exist_ok=True)

        cmd = build_worker_cmd(args, wid, episodes, worker_dir)
        log_path = os.path.join(worker_dir, "worker.log")

        worker_env = dict(base_env)
        if n_gpus > 1:
            gpu_id = wid % n_gpus
            worker_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            gpu_label = f" → GPU {gpu_id}"
        else:
            gpu_label = ""

        print(f"  Worker {wid}: {len(episodes)} episodes{gpu_label}")
        log_file = open(log_path, "w")
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=worker_env,
            cwd=os.getcwd(),
        )
        workers.append({
            "proc": proc,
            "worker_id": wid,
            "episodes": episodes,
            "worker_dir": worker_dir,
            "log_file": log_file,
            "log_path": log_path,
        })

    return workers


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------

def _get_completed_episodes(worker_dir: str) -> set:
    """Read results.jsonl to find completed episodes."""
    results_path = os.path.join(worker_dir, "results.jsonl")
    completed = set()
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "episode" in rec:
                        completed.add(int(rec["episode"]))
                except (json.JSONDecodeError, ValueError):
                    pass
    return completed


def monitor_workers(workers: list, args) -> dict:
    """Wait for all workers to complete, recycling on clean exit."""
    results = {}
    active = list(workers)
    max_eps = args.max_eps_per_subprocess or 0

    while active:
        still_running = []
        for w in active:
            rc = w["proc"].poll()
            if rc is None:
                still_running.append(w)
                continue

            w["log_file"].close()
            wid = w["worker_id"]
            completed = _get_completed_episodes(w["worker_dir"])

            if rc == 0 and max_eps > 0:
                # Check if worker has remaining episodes
                remaining = [e for e in w["episodes"] if e not in completed]
                if remaining:
                    print(f"  Worker {wid}: recycling ({len(completed)} done, "
                          f"{len(remaining)} remaining)")
                    # Re-launch with remaining episodes
                    new_cmd = build_worker_cmd(
                        args, wid, remaining, w["worker_dir"])
                    log_path = w["log_path"]
                    log_file = open(log_path, "a")
                    worker_env = os.environ.copy()
                    worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
                    if args.n_gpus > 1:
                        worker_env["CUDA_VISIBLE_DEVICES"] = str(wid % args.n_gpus)
                    proc = subprocess.Popen(
                        new_cmd,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        env=worker_env,
                        cwd=os.getcwd(),
                    )
                    w["proc"] = proc
                    w["log_file"] = log_file
                    w["episodes"] = remaining
                    still_running.append(w)
                    continue

            results[wid] = rc
            status = "✓" if rc == 0 else f"✗ (rc={rc})"
            print(f"  Worker {wid}: finished {status} "
                  f"({len(completed)} episodes)")

        active = still_running
        if active:
            time.sleep(5)

    return results


def merge_results(save_dir: str, n_workers: int):
    """Merge results.jsonl from all workers into the main directory."""
    merged_path = os.path.join(save_dir, "results.jsonl")
    all_records = []

    for wid in range(n_workers):
        worker_results = os.path.join(save_dir, f"worker_{wid}", "results.jsonl")
        if os.path.exists(worker_results):
            with open(worker_results, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            all_records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    # Sort by episode number
    all_records.sort(key=lambda r: r.get("episode", 0))

    with open(merged_path, "w") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    # Compute merged summary
    n_total = len(all_records)
    n_success = sum(1 for r in all_records if r.get("task_success"))
    success_rate = (n_success / n_total * 100) if n_total else 0.0

    # Clutter category breakdown
    low_results = [r for r in all_records if r.get("clutter_category") == "low"]
    high_results = [r for r in all_records if r.get("clutter_category") == "high"]
    n_low = len(low_results)
    n_high = len(high_results)
    low_success = sum(1 for r in low_results if r.get("task_success"))
    high_success = sum(1 for r in high_results if r.get("task_success"))
    low_rate = (low_success / n_low * 100) if n_low else 0.0
    high_rate = (high_success / n_high * 100) if n_high else 0.0

    summary = {
        "n_total": n_total,
        "n_success": n_success,
        "success_rate": round(success_rate, 2),
        "n_error": sum(1 for r in all_records if r.get("status") == "error"),
        "clutter_low_episodes": n_low,
        "clutter_low_success": low_success,
        "clutter_low_rate": round(low_rate, 2),
        "clutter_high_episodes": n_high,
        "clutter_high_success": high_success,
        "clutter_high_rate": round(high_rate, 2),
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  MERGED SUMMARY  ({n_total} episodes)")
    print(f"{'='*60}")
    print(f"  Overall Success Rate: {n_success}/{n_total} = {success_rate:.1f}%")
    print(f"")
    print(f"  Clutter Breakdown:")
    print(f"    Low  (occ ≤ threshold): "
          f"{low_success}/{n_low} = {low_rate:.1f}%  ({n_low} episodes)")
    print(f"    High (occ > threshold): "
          f"{high_success}/{n_high} = {high_rate:.1f}%  ({n_high} episodes)")
    print(f"{'='*60}")
    return all_records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="CLARO parallel orchestrator")
    p.add_argument("--method", type=str, default="claro",
                   choices=["claro", "owg", "thinkgrasp", "graspmas", "unograsp", "graspgen_naive", "oracle_tools", "robodex_vlm"],
                   help="Method to run across workers.")
    p.add_argument("--n_workers", type=int, default=4)
    p.add_argument("--n_gpus", type=int, default=1)
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--n_objects", type=int, default=15)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model_name", type=str,
                   default="gcp/google/gemini-3.1-pro-preview")
    p.add_argument("--pointing_model", type=str, default="vlm",
                   choices=["roborefer", "molmo", "vlm"])
    p.add_argument("--pointing_vlm_model", type=str,
                   default="gcp/google/gemini-3.1-pro-preview")
    p.add_argument("--max_actions", type=int, default=10)
    p.add_argument("--renderer", type=str, default="blender",
                   choices=["pybullet", "blender"])
    p.add_argument("--lighting_mode", type=str, default="easy",
                   choices=["easy", "hard"])
    p.add_argument("--vis", type=int, default=1)
    p.add_argument("--random_table_texture", type=int, default=1)
    p.add_argument("--use_planes", type=int, default=1)
    p.add_argument("--num_pc_points", type=int, default=4000)
    p.add_argument("--segmentation_model", type=str, default="sam3",
                   choices=["sam3", "sam"],
                   help="Segmentation backbone for OWG. sam3=default, sam=original SAM ViT-H.")
    p.add_argument("--diverse_prompts", action="store_true", default=False,
                   help="Use diverse instruction templates instead of fixed 'Grasp the X'.")
    p.add_argument("--two_pass_spawn", type=int, default=0)
    p.add_argument("--clutter_level", type=str, default="high",
                   choices=["low", "medium", "high"])
    p.add_argument("--occlusion_threshold", type=float, default=0.55,
                   help="Occlusion threshold for clutter categorization. "
                        "<=threshold = 'low', >threshold = 'high'.")
    p.add_argument("--annotations", type=str,
                   default="./owg_robot/assets/object_annotations_eval.json")
    p.add_argument("--graspgen_config", type=str,
                   default="checkpoints/graspgen/graspgen_robotiq_2f_140.yml")
    p.add_argument("--max_eps_per_subprocess", type=int, default=15,
                   help="Worker recycling limit (prevents PyBullet memory leak).")
    p.add_argument("--save_blend_anim", type=int, default=0, choices=[0, 1],
                   help="Save .blend animation files for offline rendering.")
    p.add_argument("--ablation", type=str, default=None,
                   choices=["no_push", "no_memory", "no_feedback", "graspnet", "gpt5"],
                   help="CLARO ablation mode. Only used with --method claro.")
    p.add_argument("--episode_list", type=str, default=None,
                   help="Comma-separated episode IDs to run (overrides --n_episodes).")
    p.add_argument("--output_dir", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if args.seed is None:
        import random
        args.seed = random.randint(0, 2**31 - 1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        save_dir = args.output_dir
    else:
        save_dir = f"rollouts/{args.method}_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  CLARO Parallel Orchestrator")
    print(f"  Workers: {args.n_workers} | GPUs: {args.n_gpus}")
    print(f"  Episodes: {args.n_episodes} | Seed: {args.seed}")
    print(f"  Model: {args.model_name}")
    print(f"  Output: {save_dir}")
    print(f"{'='*60}\n")

    # Save orchestrator config
    with open(os.path.join(save_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Assign episodes
    if args.episode_list:
        # Use explicit episode list instead of range(n_episodes)
        ep_list = sorted([int(x) for x in args.episode_list.split(",")])
        args.n_episodes = max(ep_list) + 1  # needed for demo.py seed calculation
        assignments = [[] for _ in range(args.n_workers)]
        for i, ep in enumerate(ep_list):
            assignments[i % args.n_workers].append(ep)
        print(f"  Using explicit episode list: {ep_list}")
    else:
        assignments = assign_episodes(args.n_episodes, args.n_workers)
    for wid, eps in enumerate(assignments):
        if eps:
            print(f"  Worker {wid}: episodes {eps[0]}-{eps[-1]} ({len(eps)} total)")

    # Launch
    print(f"\nLaunching {args.n_workers} workers...")
    workers = launch_workers(args, assignments, save_dir)

    # Monitor
    print(f"\nMonitoring...")
    try:
        results = monitor_workers(workers, args)
    except KeyboardInterrupt:
        print("\n  Ctrl-C received — killing workers...")
        for w in workers:
            try:
                w["proc"].kill()
            except Exception:
                pass
        sys.exit(1)

    # Merge results
    print(f"\nMerging results...")
    merge_results(save_dir, args.n_workers)

    # Check for failures
    failed = [wid for wid, rc in results.items() if rc != 0]
    if failed:
        print(f"\n  ⚠ Workers with non-zero exit: {failed}")
        print(f"    Check worker logs in {save_dir}/worker_*/worker.log")

    print(f"\nDone. Results in: {save_dir}")


if __name__ == "__main__":
    main()
