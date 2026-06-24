#!/usr/bin/env python3
"""
Compute Grounding Success Rate from experiment logs.

Grounding SR = (# episodes with at least one correct target grounding) / (# total episodes)

A correct grounding means ANY [GROUNDING] log line in the episode has match=True,
i.e., a segmentation mask produced by the method overlapped with the PyBullet ID
of the target object.

Usage:
    # Single rollout directory
    python scripts/compute_grounding_sr.py rollouts/claro_seed100_easy_20ep/

    # Multiple directories (comparison table)
    python scripts/compute_grounding_sr.py \
        rollouts/claro_seed100_easy_20ep/ \
        rollouts/owg_seed100_easy_20ep/ \
        rollouts/thinkgrasp_seed100_easy_20ep/ \
        rollouts/graspmas_seed100_easy_20ep/ \
        rollouts/unograsp_seed100_easy_20ep/

    # Use .log file directly
    python scripts/compute_grounding_sr.py rollouts/claro_seed100_easy_20ep.log
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict


# Pattern matches all [GROUNDING] lines across methods
# Examples:
#   [GROUNDING] obj_id=15, target_obj_id=12, match=False, target_intended=True, name='shoe'
#   [GROUNDING] marker=3, obj_id=12, target_obj_id=12, match=True
#   [GROUNDING] pixel=(245,180), obj_id=12, target_obj_id=12, match=True
#   [GROUNDING] obj_id=12, target_obj_id=12, match=True
GROUNDING_PATTERN = re.compile(r'\[GROUNDING\].*?match=(True|False)')

# Episode boundary pattern (all methods print this)
EPISODE_START_PATTERN = re.compile(
    r'(?:═+ Episode (\d+)|Episode (\d+)/|'
    r'\[Episode (\d+)\]|── Episode (\d+))'
)


def parse_log_file(log_path: str) -> dict:
    """
    Parse a log file and return per-episode grounding results.

    Returns:
        dict: {episode_index: {"grounding_attempts": int, "any_match": bool}}
    """
    episodes = defaultdict(lambda: {"grounding_attempts": 0, "any_match": False})
    current_episode = 0

    with open(log_path, 'r', errors='replace') as f:
        for line in f:
            # Detect episode boundary
            ep_match = EPISODE_START_PATTERN.search(line)
            if ep_match:
                # Get the first non-None group
                for g in ep_match.groups():
                    if g is not None:
                        current_episode = int(g)
                        break

            # Detect grounding line
            gr_match = GROUNDING_PATTERN.search(line)
            if gr_match:
                match_val = gr_match.group(1) == 'True'
                episodes[current_episode]["grounding_attempts"] += 1
                if match_val:
                    episodes[current_episode]["any_match"] = True

    return dict(episodes)


def find_log_file(rollout_path: str) -> str:
    """Find the log file for a rollout (either .log file or directory with logs)."""
    p = Path(rollout_path)

    # If it's already a .log file
    if p.is_file() and p.suffix == '.log':
        return str(p)

    # If it's a directory, look for the parallel .log file
    if p.is_dir():
        # Check for sibling .log file (e.g., rollouts/foo/ -> rollouts/foo.log)
        sibling_log = p.with_suffix('.log')
        if sibling_log.exists():
            return str(sibling_log)

        # Check for .log files inside the directory
        logs = list(p.glob('*.log'))
        if logs:
            # Use the largest one (main log)
            return str(max(logs, key=lambda x: x.stat().st_size))

    raise FileNotFoundError(f"No log file found for: {rollout_path}")


def compute_grounding_sr(episodes: dict) -> dict:
    """
    Compute grounding SR from parsed episode data.

    Returns:
        dict with keys: total_episodes, grounded_episodes, grounding_sr,
                        episodes_with_no_attempts, per_episode
    """
    total = len(episodes)
    grounded = sum(1 for ep in episodes.values() if ep["any_match"])
    no_attempts = sum(1 for ep in episodes.values() if ep["grounding_attempts"] == 0)

    return {
        "total_episodes": total,
        "grounded_episodes": grounded,
        "grounding_sr": grounded / total if total > 0 else 0.0,
        "episodes_with_no_grounding_attempts": no_attempts,
        "total_grounding_attempts": sum(ep["grounding_attempts"] for ep in episodes.values()),
        "per_episode": {
            ep_idx: {
                "grounded": ep["any_match"],
                "attempts": ep["grounding_attempts"]
            }
            for ep_idx, ep in sorted(episodes.items())
        }
    }


def infer_method(path: str) -> str:
    """Infer method name from path."""
    name = Path(path).stem if Path(path).is_file() else Path(path).name
    for method in ['claro', 'owg', 'thinkgrasp', 'graspmas', 'unograsp']:
        if method in name.lower():
            return method
    return name


def main():
    parser = argparse.ArgumentParser(
        description="Compute Grounding SR from experiment logs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('paths', nargs='+',
                        help='Rollout directories or .log files')
    parser.add_argument('--json', action='store_true',
                        help='Output results as JSON')
    parser.add_argument('--per-episode', action='store_true',
                        help='Show per-episode breakdown')
    args = parser.parse_args()

    results = {}

    for path in args.paths:
        method = infer_method(path)
        try:
            log_file = find_log_file(path)
        except FileNotFoundError as e:
            print(f"⚠ {e}", file=sys.stderr)
            continue

        episodes = parse_log_file(log_file)

        if not episodes:
            print(f"⚠ No episodes found in {log_file}", file=sys.stderr)
            continue

        metrics = compute_grounding_sr(episodes)
        metrics["log_file"] = log_file
        metrics["method"] = method
        results[method] = metrics

    if not results:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(results, indent=2))
        return

    # Print table
    print("\n" + "=" * 70)
    print(f"{'Method':<12} {'Episodes':<10} {'Grounded':<10} {'No Attempt':<12} {'Grounding SR':<12}")
    print("-" * 70)
    for method, m in sorted(results.items()):
        sr_pct = m['grounding_sr'] * 100
        print(f"{method:<12} {m['total_episodes']:<10} {m['grounded_episodes']:<10} "
              f"{m['episodes_with_no_grounding_attempts']:<12} {sr_pct:.1f}%")
    print("=" * 70)

    if args.per_episode:
        print("\nPer-Episode Breakdown:")
        for method, m in sorted(results.items()):
            print(f"\n  {method}:")
            for ep_idx, ep_data in m["per_episode"].items():
                status = "✓" if ep_data["grounded"] else "✗"
                print(f"    Episode {ep_idx:>3}: {status}  ({ep_data['attempts']} attempts)")


if __name__ == '__main__':
    main()
