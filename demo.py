#!/usr/bin/env python3
"""
demo.py — Environment interface for CLARO and baseline methods.

This script sets up the simulation environment (PyBullet + Blender rendering),
spawns objects, and dispatches to the appropriate method (--method flag).

Methods:
  claro   — CLARO-Agent (VLM-driven agentic grasping with perception + planning)
  (future baselines can be added here)

The environment provides:
  - RGB-D image capture
  - Object spawning with configurable clutter
  - Grasp and push execution
  - Success checking (target in basket)
  - Video recording and .blend export

Usage:
    python demo.py --method claro --n_episodes 10 --model_name gcp/google/gemini-3.1-pro-preview
"""

import sys
import os
import logging
logging.disable(logging.WARNING)

# Load .env file (API keys) into environment
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _ef:
        for _line in _ef:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _val = _line.split("=", 1)
                os.environ.setdefault(_key.strip(), _val.strip())

# Patch deprecated numpy aliases (needed by graspnetAPI)
import numpy as _np
for _attr in ('float', 'int', 'bool', 'complex', 'object', 'str'):
    if not hasattr(_np, _attr):
        setattr(_np, _attr, getattr(__builtins__, _attr, None) or eval(_attr))

# Add the grconvnet and langsam folder to the system path so internal imports work
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)
sys.path.append(os.path.join(base_dir, 'third_party'))
sys.path.append(os.path.join(base_dir, 'third_party', 'grconvnet'))
sys.path.append(os.path.join(base_dir, 'third_party', 'langsam'))

import random
import json
import io
import contextlib
import argparse
import numpy as np
import cv2
import time
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

# Environment
from owg_robot.ui import RobotEnvUI
from owg.utils.config import load_config


# ---------------------------------------------------------------------------
# Constants & Benchmark Config
# ---------------------------------------------------------------------------

import yaml

def _load_benchmark_config(path="./config/benchmark.yaml"):
    """Load the unified benchmark config shared by all methods."""
    with open(path) as f:
        return yaml.safe_load(f)

BENCHMARK_CFG = _load_benchmark_config()
MAX_ACTIONS_PER_SCENE = BENCHMARK_CFG["max_actions"]
VIDEO_OUTPUT_FPS = 10
DEFAULT_MODEL = "gcp/google/gemini-3.1-pro-preview"


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

class Tee:
    """Write to multiple streams simultaneously."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _free_gpu_memory() -> None:
    """Release GPU memory between episodes."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _safe_close_demo(demo_obj) -> None:
    """Safely close a RobotEnvUI instance."""
    if demo_obj is None:
        return
    try:
        demo_obj.close()
    except Exception:
        pass


def check_target_in_basket(env, target_obj_id: int) -> bool:
    """Check if target object has been placed in the basket/tray."""
    import pybullet as p
    try:
        pos, _ = p.getBasePositionAndOrientation(target_obj_id)
    except Exception:
        return False
    target_zone = getattr(env, 'TARGET_ZONE_POS', [0.7, 0.0, 0.785])
    dx = abs(pos[0] - target_zone[0])
    dy = abs(pos[1] - target_zone[1])
    dz = pos[2] - target_zone[2]
    return dx < 0.15 and dy < 0.15 and dz > -0.05 and dz < 0.25


# ---------------------------------------------------------------------------
# Method dispatch
# ---------------------------------------------------------------------------

def run_episode_claro(demo, target_name, target_obj_id, base_path,
                      args, models_dict, initial_seg=None, log_file=None,
                      task_instruction=None):
    """Run one episode using the CLARO agent."""
    from claro import run_claro_episode

    # Ablation: gpt5 overrides model_name
    _model = args.model_name
    if getattr(args, "ablation", None) == "gpt5":
        _model = "openai/openai/gpt-5.4"

    return run_claro_episode(
        demo=demo,
        target_name=target_name,
        target_obj_id=target_obj_id,
        base_path=base_path,
        molmo_processor=models_dict.get("molmo_processor"),
        molmo_model=models_dict.get("molmo_model"),
        sam_model=models_dict["sam_model"],
        graspgen_sampler=models_dict.get("graspgen_sampler"),
        graspnet_model=models_dict.get("graspnet_model"),
        max_actions=args.max_actions,
        model_name=_model,
        verbose=bool(args.verbose),
        log_file=log_file,
        initial_seg=initial_seg,
        check_success_fn=check_target_in_basket,
        ablation=getattr(args, "ablation", None),
        task_instruction=task_instruction,
    )

def run_episode_owg(demo, target_name, target_obj_id, base_path,
                    args, models_dict, initial_seg=None, log_file=None,
                    task_instruction=None):
    """Run one episode using OWG baseline."""
    record = demo.run_episode(target_name=target_name, base_path=base_path,
                              max_actions=args.max_actions,
                              task_instruction=task_instruction)

    # Normalize output fields to match demo_new.py summary format.
    return {
        "status": record.get("status"),
        "task_success": record.get("status") == "success",
        "target_name": record.get("target_name", target_name),
        "total_vlm_steps": record.get("steps", 0),
        "manipulation_actions": record.get("steps", 0),
        "grasp_attempts": record.get("steps", 0),
        "grasp_successes": 1 if record.get("status") == "success" else 0,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": [],
        "action_history": [],
        "fail_reason": record.get("fail_reason"),
        **record,
    }


def run_episode_thinkgrasp(demo, target_name, target_obj_id, base_path,
                           args, models_dict, initial_seg=None, log_file=None,
                           task_instruction=None):
    """Run one episode using ThinkGrasp baseline."""
    record = demo.run_episode(target_name=target_name, base_path=base_path,
                              max_actions=args.max_actions,
                              task_instruction=task_instruction)

    return {
        "status": record.get("status"),
        "task_success": record.get("status") == "success",
        "target_name": record.get("target_name", target_name),
        "total_vlm_steps": record.get("steps", 0),
        "manipulation_actions": record.get("steps", 0),
        "grasp_attempts": record.get("steps", 0),
        "grasp_successes": 1 if record.get("status") == "success" else 0,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": [],
        "action_history": [],
        "fail_reason": record.get("fail_reason"),
        **record,
    }


def run_episode_graspmas(demo, target_name, target_obj_id, base_path,
                         args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using GraspMAS baseline."""
    from graspmas.agent import run_graspmas_episode

    return run_graspmas_episode(
        demo=demo,
        target_name=target_name,
        target_obj_id=target_obj_id,
        base_path=base_path,
        api_file=args.graspmas_api_file,
        max_round=args.graspmas_max_round,
        max_actions=args.max_actions,
        verbose=bool(args.verbose),
        log_file=log_file,
        check_success_fn=check_target_in_basket,
    )


def run_episode_unograsp(demo, target_name, target_obj_id, base_path,
                         args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using UnoGrasp baseline."""
    from unograsp.agent import run_unograsp_episode

    return run_unograsp_episode(
        demo=demo,
        target_name=target_name,
        target_obj_id=target_obj_id,
        base_path=base_path,
        unograsp_model=models_dict["unograsp_model"],
        sam_model=models_dict["sam_model"],
        graspnet_model=models_dict["graspnet_model"],
        max_actions=args.max_actions,
        n_grasp_attempts=BENCHMARK_CFG.get("shared", {}).get("n_grasp_attempts", 2),
        verbose=bool(args.verbose),
        log_file=log_file,
        check_success_fn=check_target_in_basket,
    )


def run_episode_unograsp_gsam(demo, target_name, target_obj_id, base_path,
                              args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using UnoGrasp + GroundedSAM + GraspNet (authors' pipeline)."""
    from unograsp.agent_gsam import run_unograsp_gsam_episode

    return run_unograsp_gsam_episode(
        demo=demo,
        target_name=target_name,
        target_obj_id=target_obj_id,
        base_path=base_path,
        unograsp_model=models_dict["unograsp_model"],
        grounded_sam_model=models_dict["grounded_sam_model"],
        graspnet_model=models_dict["graspnet_model"],
        max_actions=args.max_actions,
        n_grasp_attempts=BENCHMARK_CFG.get("shared", {}).get("n_grasp_attempts", 2),
        verbose=bool(args.verbose),
        log_file=log_file,
        check_success_fn=check_target_in_basket,
    )


def run_episode_robodex_vlm(demo, target_name, target_obj_id, base_path,
                            args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using RoboDexVLM baseline."""
    from robodex_vlm_baseline import run_robodex_vlm_episode

    _robodex_cfg = BENCHMARK_CFG.get("robodex_vlm", {})

    return run_robodex_vlm_episode(
        demo=demo,
        target_name=target_name,
        target_obj_id=target_obj_id,
        base_path=base_path,
        langsam_actor=models_dict["langsam_actor"],
        graspgen_sampler=models_dict["graspgen_sampler"],
        sam_model=models_dict["sam_model"],
        model_name=models_dict.get("robodex_vlm_model", "openai/openai/gpt-5.4"),
        max_actions=args.max_actions,
        max_memory_entries=_robodex_cfg.get("max_memory_entries", 20),
        verbose=bool(args.verbose),
    )


def run_episode_oracle_tools(demo, target_name, target_obj_id, base_path,
                             args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using Oracle-Tools baseline (no LLM planning).

    Strategy:
        1. Use perceive_find_object (VLM pointer + SAM3) to locate target
        2. Match SAM mask to PyBullet ID via seg overlap
        3. execute_grasp_and_remove on target
        4. If grasp fails → push target in a random direction, then retry from step 1
        5. Repeat until target in basket or action budget exhausted

    This isolates the perception+manipulation stack from LLM planning:
    the "planner" is a trivial fixed-policy loop (always grasp target,
    push on failure). Demonstrates how much LLM planning contributes
    beyond having good tools.
    """
    import random as _rng
    from tools import perceive_find_object, execute_grasp_and_remove, execute_push

    env = demo.env
    sam_model = models_dict["sam_model"]
    graspgen_sampler = models_dict["graspgen_sampler"]
    molmo_processor = models_dict.get("molmo_processor")
    molmo_model = models_dict.get("molmo_model")
    max_actions = args.max_actions

    # Deterministic randomness for push directions
    step_rng = _rng.Random(args.seed * 1000 if args.seed else 42)
    push_directions = ["left", "right", "up", "down"]

    grasp_attempts = 0
    grasp_successes = 0
    push_attempts = 0
    push_successes = 0
    objects_removed = []
    action_history = []
    task_success = False
    status = "budget_exhausted"
    fail_reason = None
    manipulation_actions = 0
    grounding_hit = False

    print(f"  [Oracle-Tools] Starting — max {max_actions} manipulation actions")
    print(f"  [Oracle-Tools] Target: '{target_name}' (obj_id={target_obj_id})")
    print(f"  [Oracle-Tools] Strategy: find → grasp → (if fail: push → repeat)")

    step = 0
    consecutive_perception_failures = 0

    while manipulation_actions < max_actions:
        step += 1
        print(f"\n  [Oracle-Tools] === Step {step} (actions used: {manipulation_actions}/{max_actions}) ===")

        # ── Check success ──
        if check_target_in_basket(env, target_obj_id):
            task_success = True
            status = "success"
            print(f"  ✓ TARGET IN BASKET!")
            break

        # ── 1. Perceive: find target object ──
        env.reset_robot()
        env.dummy_simulation_steps(10)
        rgb, depth, seg = env.camera.get_cam_img()

        print(f"  [Oracle-Tools] Calling perceive_find_object('{target_name}')...")
        labelled_img, marker_map, detections, find_status = perceive_find_object(
            rgb=rgb,
            target_name=target_name,
            molmo_processor=molmo_processor,
            molmo_model=molmo_model,
            sam_model=sam_model,
            verbose=True,
            target_display_name=target_name,
        )

        if find_status != "found" or not detections:
            consecutive_perception_failures += 1
            print(f"  [Oracle-Tools] Target not found (status={find_status}). "
                  f"Consecutive failures: {consecutive_perception_failures}")
            action_history.append({
                "step": step, "action": "find_object",
                "target": target_name, "result": "not_found",
            })
            if consecutive_perception_failures >= 3:
                fail_reason = "perception_failure_3x"
                status = "perception_failure"
                print(f"  [Oracle-Tools] 3 consecutive perception failures — giving up.")
                break
            # Try a random push to shuffle the scene
            print(f"  [Oracle-Tools] Pushing randomly to reveal target...")
            push_dir = step_rng.choice(push_directions)
            # Use a dummy mask (center region) for the push
            H, W = rgb.shape[:2]
            dummy_mask = np.zeros((H, W), dtype=np.uint8)
            dummy_mask[H//4:3*H//4, W//4:3*W//4] = 1
            env.set_recording_motion(True)
            push_result = execute_push(
                demo=demo, obj_id=target_obj_id, direction=push_dir,
                target_mask=dummy_mask, occupancy_mask=dummy_mask,
                distance_cm=8.0, verbose=True,
            )
            env.set_recording_motion(False)
            manipulation_actions += 1
            push_attempts += 1
            if push_result.get("success"):
                push_successes += 1
            action_history.append({
                "step": step, "action": "push_blind",
                "direction": push_dir, "success": push_result.get("success", False),
            })
            continue

        consecutive_perception_failures = 0

        # ── 2. Match SAM mask to PyBullet object via seg overlap ──
        det = detections[0]  # take first detection
        det_mask = det["mask"].astype(bool)

        # Find best-overlapping PyBullet object
        best_obj_id = None
        best_overlap = 0
        for oid in env.obj_ids:
            env_mask = (seg == oid)
            overlap = int((det_mask & env_mask).sum())
            if overlap > best_overlap:
                best_overlap = overlap
                best_obj_id = oid

        # Log grounding accuracy
        _grounding_match = (best_obj_id == target_obj_id)
        if _grounding_match:
            grounding_hit = True
        print(f"  [GROUNDING] obj_id={best_obj_id}, "
              f"target_obj_id={target_obj_id}, "
              f"match={_grounding_match}, "
              f"overlap_px={best_overlap}")

        action_history.append({
            "step": step, "action": "find_object",
            "target": target_name, "result": "found",
            "matched_obj_id": best_obj_id,
            "is_target": _grounding_match,
            "overlap_px": best_overlap,
        })

        if best_obj_id is None or best_overlap < 50:
            print(f"  [Oracle-Tools] Mask matched no object (overlap={best_overlap}px)")
            consecutive_perception_failures += 1
            continue

        # ── 3. Grasp the detected object ──
        print(f"  [Oracle-Tools] Attempting grasp on obj_id={best_obj_id} "
              f"(is_target={_grounding_match})...")
        env.set_recording_motion(True)
        grasp_result = execute_grasp_and_remove(
            demo=demo,
            obj_id=best_obj_id,
            sam_mask=det_mask.astype(np.uint8),
            sam_model=sam_model,
            graspgen_sampler=graspgen_sampler,
            verbose=True,
        )
        env.set_recording_motion(False)

        manipulation_actions += 1
        grasp_attempts += 1

        if grasp_result.get("success"):
            grasp_successes += 1
            # Resolve name
            try:
                obj_idx = env.obj_ids.index(best_obj_id)
                obj_name = env.obj_names[obj_idx]
            except (ValueError, IndexError):
                obj_name = f"obj_{best_obj_id}"
            objects_removed.append(obj_name)
            print(f"    ✓ Grasp succeeded — '{obj_name}' removed")
            action_history.append({
                "step": step, "action": "grasp",
                "obj_id": best_obj_id, "obj_name": obj_name,
                "is_target": _grounding_match, "success": True,
            })
        else:
            print(f"    ✗ Grasp failed — pushing to rearrange")
            action_history.append({
                "step": step, "action": "grasp",
                "obj_id": best_obj_id,
                "is_target": _grounding_match, "success": False,
            })

            # ── 4. Push on grasp failure ──
            if manipulation_actions < max_actions:
                push_dir = step_rng.choice(push_directions)
                print(f"  [Oracle-Tools] Pushing '{push_dir}' to rearrange...")

                # Re-perceive for push mask (use the detection mask + full scene)
                _, _, seg_fresh = env.camera.get_cam_img()
                # Use detected mask as target, full scene as occupancy
                occ_mask = (seg_fresh > 0).astype(np.uint8)

                env.set_recording_motion(True)
                push_result = execute_push(
                    demo=demo,
                    obj_id=best_obj_id,
                    direction=push_dir,
                    target_mask=det_mask.astype(np.uint8),
                    occupancy_mask=occ_mask,
                    distance_cm=8.0,
                    verbose=True,
                )
                env.set_recording_motion(False)

                manipulation_actions += 1
                push_attempts += 1
                if push_result.get("success"):
                    push_successes += 1
                    print(f"    ✓ Push executed ({push_dir})")
                else:
                    print(f"    ✗ Push failed ({push_dir})")
                action_history.append({
                    "step": step, "action": "push",
                    "direction": push_dir, "success": push_result.get("success", False),
                })

    # ── Final success check ──
    if not task_success and check_target_in_basket(env, target_obj_id):
        task_success = True
        status = "success"
        print(f"  ✓ TARGET IN BASKET!")

    if task_success:
        print(f"\n  [Oracle-Tools] ✓ SUCCESS after {manipulation_actions} actions "
              f"({grasp_attempts}G/{push_attempts}P)")
    else:
        if not fail_reason:
            fail_reason = "budget_exhausted"
        print(f"\n  [Oracle-Tools] ✗ FAILED — {manipulation_actions} actions, "
              f"{grasp_successes}/{grasp_attempts} grasps, "
              f"{push_successes}/{push_attempts} pushes")

    return {
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "total_vlm_steps": step,
        "manipulation_actions": manipulation_actions,
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": push_attempts,
        "push_successes": push_successes,
        "objects_removed": objects_removed,
        "action_history": action_history,
        "fail_reason": fail_reason,
        "grounding_hit": grounding_hit,
    }


def run_episode_graspgen_naive(demo, target_name, target_obj_id, base_path,
                               args, models_dict, initial_seg=None, log_file=None):
    """Run one episode using GraspGen-Naive baseline.

    Strategy: For each visible object, run GraspGen on its point cloud.
    Select the object whose best grasp has the highest confidence, then
    execute that grasp. No VLM, no target awareness — just always pick
    the most graspable object in the scene.
    """
    from tools import execute_grasp_and_remove

    env = demo.env
    sam_model = models_dict["sam_model"]
    graspgen_sampler = models_dict["graspgen_sampler"]
    max_actions = args.max_actions

    grasp_attempts = 0
    grasp_successes = 0
    objects_removed = []
    task_success = False
    status = "budget_exhausted"
    fail_reason = None

    print(f"  [GraspGen-Naive] Starting — max {max_actions} grasp attempts")
    print(f"  [GraspGen-Naive] Target: '{target_name}' (obj_id={target_obj_id})")

    for step in range(max_actions):
        # Check success before acting (consistent with other methods)
        if step > 0 and check_target_in_basket(env, target_obj_id):
            task_success = True
            status = "success"
            print(f"  ✓ TARGET IN BASKET after {step} grasps!")
            break

        # Get fresh observation with seg buffer
        env.reset_robot()
        env.dummy_simulation_steps(10)
        rgb, depth, seg = env.camera.get_cam_img()

        # Find all visible object IDs
        visible_ids = set(np.unique(seg)) & set(env.obj_ids)
        if not visible_ids:
            print(f"  [GraspGen-Naive] Step {step}: No visible objects — stopping.")
            fail_reason = "no_visible_objects"
            status = "no_objects"
            break

        # For each visible object, get its mask and pixel count
        # Filter to objects with enough pixels to attempt a grasp
        candidates = []
        for oid in visible_ids:
            mask = (seg == oid).astype(np.uint8)
            n_px = int(mask.sum())
            if n_px >= 100:  # minimum pixels for GraspGen
                candidates.append((oid, mask, n_px))

        if not candidates:
            print(f"  [GraspGen-Naive] Step {step}: No objects large enough — stopping.")
            fail_reason = "no_graspable_objects"
            status = "perception_failure"
            break

        # Run GraspGen on a random subset of candidates (no size bias)
        # Shuffle deterministically based on episode seed + step
        import random as _rng
        _step_rng = _rng.Random(args.seed * 1000 + step if args.seed else step)
        _step_rng.shuffle(candidates)
        candidates = candidates[:5]  # cap at 5 for runtime

        best_obj_id = None
        best_mask = None
        best_conf = -1.0
        best_obj_name = ""

        from tools import _build_pc_from_mask, _run_graspgen, _TABLE_Z
        camera = env.camera
        cam2rb = env.cam_to_robot_base

        for oid, mask, n_px in candidates:
            pc_robot = _build_pc_from_mask(camera, cam2rb, mask)
            if len(pc_robot) < 50:
                continue
            grasps_np, confs_np = _run_graspgen(pc_robot, graspgen_sampler)
            if len(grasps_np) == 0:
                continue

            # Filter by angle (≤60° from vertical) and table clearance
            for i in range(len(grasps_np)):
                pose = grasps_np[i]
                approach = pose[:3, 2]
                angle = np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))
                if angle > 60.0 or pose[2, 3] < _TABLE_Z:
                    continue
                if float(confs_np[i]) > best_conf:
                    best_conf = float(confs_np[i])
                    best_obj_id = oid
                    best_mask = mask

        if best_obj_id is None:
            print(f"  [GraspGen-Naive] Step {step}: No feasible grasps on any object.")
            fail_reason = "no_feasible_grasps"
            status = "grasp_failure"
            break

        # Resolve name
        try:
            obj_idx = env.obj_ids.index(best_obj_id)
            best_obj_name = env.obj_names[obj_idx]
        except (ValueError, IndexError):
            best_obj_name = f"obj_{best_obj_id}"

        n_pixels = int(best_mask.sum())
        print(f"  [GraspGen-Naive] Step {step}: Grasping '{best_obj_name}' "
              f"(obj_id={best_obj_id}, {n_pixels}px, best_conf={best_conf:.3f})")

        # ── Grounding log ──
        _grounding_match = (best_obj_id == target_obj_id)
        print(f"  [GROUNDING] obj_id={best_obj_id}, "
              f"target_obj_id={target_obj_id}, "
              f"match={_grounding_match}")

        # Execute grasp using full pipeline (with retries + re-perception)
        env.set_recording_motion(True)
        grasp_result = execute_grasp_and_remove(
            demo=demo,
            obj_id=best_obj_id,
            sam_mask=best_mask,
            sam_model=sam_model,
            graspgen_sampler=graspgen_sampler,
            verbose=bool(args.verbose),
        )
        env.set_recording_motion(False)

        grasp_attempts += 1
        if grasp_result.get("success"):
            grasp_successes += 1
            objects_removed.append(best_obj_name)
            print(f"    ✓ Grasp succeeded — '{best_obj_name}' removed")
        else:
            print(f"    ✗ Grasp failed")

    # Final success check
    if not task_success and check_target_in_basket(env, target_obj_id):
        task_success = True
        status = "success"
        print(f"  ✓ TARGET IN BASKET!")

    if task_success:
        print(f"  [GraspGen-Naive] SUCCESS after {grasp_attempts} grasps")
    else:
        print(f"  [GraspGen-Naive] FAILED — {grasp_attempts} grasps, "
              f"{grasp_successes} successful")

    return {
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "total_vlm_steps": 0,
        "manipulation_actions": grasp_attempts,
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": objects_removed,
        "action_history": [],
        "fail_reason": fail_reason,
    }


# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

def create_environment(cfg, args, scene_obj_names, scene_obj_folders,
                       episode_seed, ep_rng, clutter_two_pass,
                       clutter_basket_scale):
    """Create a RobotEnvUI with the given configuration."""
    demo = RobotEnvUI(
        cfg,
        selected_obj_names=scene_obj_names,
        selected_obj_folders=scene_obj_folders,
        asset_path=args.asset_path,
        use_basket=True,
        basket_scale=clutter_basket_scale,
        basket_wall_height=0.12,
        use_planes=bool(args.use_planes),
        two_pass_spawn=clutter_two_pass,
        policy_type=args.method,
    )
    return demo


def setup_blender_rendering(demo, args, episode_seed, worker_id=None):
    """Enable Blender rendering on a demo environment."""
    env_ = demo.env
    infra_ids = [
        getattr(env_, "planeID", None),
        getattr(env_, "target_table_id", None),
        getattr(env_, "target_id", None),
        getattr(env_, "UR5Stand_id", None),
        getattr(env_, "robot_id", None),
        getattr(env_, "basket_id", None),
    ]
    demo.env.camera.set_blender_infrastructure_ids(
        [i for i in infra_ids if i is not None])
    demo.env.camera.set_table_texture_seed(episode_seed)
    lighting = ("pybullet_match" if args.lighting_mode == "easy"
                else "random_indoor_hdri")
    blender_port = args.blender_port
    if worker_id is not None:
        blender_port = 12000 + worker_id
    demo.env.camera.enable_blender_rendering(
        physics_client_id=demo.env.physicsClient,
        engine="EEVEE",
        lighting=lighting,
        random_table_texture=bool(args.random_table_texture),
        add_directional_light=False,
        port=blender_port,
        quiet=True,
    )
    demo.env.start_motion_recording(playback_fps=30)


def settle_scene(demo, args):
    """Remove containment walls/basket and let objects settle."""
    import pybullet as p

    if demo.env.has_containment_walls():
        demo.env.remove_containment_walls()
        _vis_saved = demo.env.vis
        demo.env.vis = False
        demo.env.wait_until_all_still(max_wait_epochs=2000)
        demo.env.vis = _vis_saved
        demo.env.remove_out_of_bounds_objs(width=0.8)
        demo.env.update_obj_states()

    if getattr(demo.env, "basket_id", None) is not None:
        p.removeBody(demo.env.basket_id)
        if args.verbose:
            print("[env] Removed spawn basket")
        demo.env.basket_id = None
        _vis_saved = demo.env.vis
        demo.env.vis = False
        demo.env.wait_until_all_still(max_wait_epochs=2000)
        demo.env.vis = _vis_saved
        demo.env.remove_out_of_bounds_objs(width=0.8)
        demo.env.update_obj_states()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="CLARO: Environment interface for VLM-driven grasping"
    )
    # Method selection
    p.add_argument("--method", type=str, default="claro",
                   choices=["claro", "owg", "thinkgrasp", "graspmas", "unograsp"],
                   help="Method to run.")
    p.add_argument("--ablation", type=str, default=None,
                   choices=["no_push", "no_memory", "no_feedback", "graspnet", "gpt5",
                            "memory_images_only", "memory_text_only", "memory_actions_only"],
                   help="CLARO ablation mode. Only used with --method claro.")

    # Episode config
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--n_objects", type=int, default=15)
    p.add_argument("--max_actions", type=int, default=MAX_ACTIONS_PER_SCENE)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--only_ep", type=int, default=None)
    p.add_argument("--episodes", type=str, default=None,
                   help="Comma-separated episode indices.")

    # Model config
    p.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    p.add_argument("--pointing_model", type=str, default="vlm",
                   choices=["roborefer", "molmo", "vlm"])
    p.add_argument("--pointing_vlm_model", type=str, default=DEFAULT_MODEL)

    # Environment config
    p.add_argument("--vis", type=int, default=1)
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument("--asset_path", type=str, default="./owg_robot/assets")
    p.add_argument("--annotations", type=str,
                   default="./owg_robot/assets/object_annotations_eval.json")
    p.add_argument("--renderer", type=str, default="blender",
                   choices=["pybullet", "blender"])
    p.add_argument("--segmentation_model", type=str, default="sam3",
                   choices=["sam3", "sam"],
                   help="Segmentation backbone for OWG/ThinkGrasp. "
                        "sam3=Ultralytics SAM3 (default), sam=original SAM ViT-H.")
    p.add_argument("--random_table_texture", type=int, default=1, choices=[0, 1])
    p.add_argument("--lighting_mode", type=str, default="easy",
                   choices=["easy", "hard"])
    p.add_argument("--use_planes", type=int, default=1, choices=[0, 1])
    p.add_argument("--clutter_level", type=str, default="high",
                   choices=["low", "medium", "high"])
    p.add_argument("--two_pass_spawn", type=int, default=0)
    p.add_argument("--occlusion_threshold", type=float, default=0.60,
                   help="Occlusion threshold for clutter categorization. "
                        "<=threshold = 'low', >threshold = 'high'.")
    p.add_argument("--diverse_prompts", action="store_true", default=False,
                   help="Use diverse instruction templates instead of fixed "
                        "'Grasp the X'. Templates from prompts/diverse_task_templates.txt.")

    # GraspGen config
    p.add_argument("--graspgen_config", type=str,
                   default="checkpoints/graspgen/graspgen_robotiq_2f_140.yml")
    p.add_argument("--num_pc_points", type=int,
                   default=BENCHMARK_CFG.get("claro", {}).get("num_pc_points", 4000))

    # Output config
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--blender_port", type=int, default=12000)
    p.add_argument("--worker_id", type=int, default=None)
    p.add_argument("--save_blend_anim", type=int, default=0)
    p.add_argument("--max_eps_per_subprocess", type=int, default=0)

    # GraspMAS config
    p.add_argument("--graspmas_api_file", type=str, default="api.key")
    p.add_argument("--graspmas_max_round", type=int, default=5)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    cfg = load_config("./config/pyb/env.yaml")

    # Override env.yaml with benchmark.yaml shared settings
    cfg.n_grasp_attempts = BENCHMARK_CFG["n_grasp_attempts"]
    cfg.n_action_attempts = BENCHMARK_CFG["n_action_attempts"]
    cfg.finger_length = BENCHMARK_CFG["finger_length"]
    cfg.camera.img_size = BENCHMARK_CFG["camera"]["img_size"]
    cfg.camera.fov = BENCHMARK_CFG["camera"]["fov"]

    # Apply method-specific benchmark settings
    if args.method == "owg" and "owg" in BENCHMARK_CFG:
        owg_cfg = BENCHMARK_CFG["owg"]
        cfg.n_grasp_generation = owg_cfg.get("n_grasp_generation", 4)
        cfg.policy.vis = owg_cfg.get("vis", True)
        cfg.policy.use_grasp_ranker = owg_cfg.get("use_grasp_ranker", True)
        cfg.policy.config_path = owg_cfg.get("policy_config", "./config/pyb/OWG.yaml")

    if args.seed is not None:
        base_seed = int(args.seed)
    else:
        base_seed = random.randint(0, 2**31 - 1)
    cfg.seed = base_seed

    if args.vis is not None:
        cfg.policy.vis = bool(args.vis)
    cfg.n_objects = int(args.n_objects)

    # Load diverse prompt templates if requested
    _diverse_templates = []
    if args.diverse_prompts:
        _templates_path = os.path.join(os.path.dirname(__file__),
                                       "prompts", "diverse_task_templates.txt")
        with open(_templates_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    _diverse_templates.append(line)
        assert len(_diverse_templates) >= 10, \
            f"Expected >=10 templates, got {len(_diverse_templates)}"
        print(f"[diverse_prompts] Loaded {len(_diverse_templates)} instruction templates")

    print(f"\n{'='*60}")
    print(f"  CLARO Environment Interface")
    print(f"  Method: {args.method}")
    print(f"  Planner: {args.model_name}")
    print(f"  Pointer: {args.pointing_vlm_model}")
    print(f"  Episodes: {args.n_episodes} | Objects: {args.n_objects} | "
          f"Budget: {args.max_actions}")
    print(f"  Renderer: {args.renderer} | Seed: {base_seed}")
    if args.diverse_prompts:
        print(f"  Diverse prompts: YES ({len(_diverse_templates)} templates)")
    print(f"{'='*60}")

    # ── Load object annotations ──
    annotations_path = args.annotations
    if not os.path.isfile(annotations_path):
        raise FileNotFoundError(f"Annotations not found: {annotations_path}")

    with open(annotations_path, "r", encoding="utf-8") as f:
        all_annotations = json.load(f)

    def _is_graspable_size(entry, min_cm=3.0, max_cm=8.0):
        s = entry.get("size_cm", {})
        if not s:
            return True
        dims = [s.get("height", 0), s.get("width", 0), s.get("length", 0)]
        return all(d >= min_cm for d in dims) and sum(d < max_cm for d in dims) >= 2

    target_pool_raw = [e for e in all_annotations if e.get("role") == "target"]
    target_pool = [e for e in target_pool_raw if _is_graspable_size(e)]
    distractor_pool = [e for e in all_annotations if e.get("role") == "distractor"]
    if len(target_pool) < len(target_pool_raw):
        print(f"[objects] Size filter: {len(target_pool_raw)} → {len(target_pool)} targets")

    asset_dirs = {
        "unified": "./owg_robot/assets/unified_objects",
        "dtc": "./owg_robot/assets/dtc_objects",
    }
    for entry in target_pool + distractor_pool:
        source = entry.get("source", "unified")
        base_dir = asset_dirs.get(source, asset_dirs["unified"])
        entry["obj_folder"] = os.path.join(
            os.path.basename(base_dir) + "/" + entry["obj_name"])

    print(f"[objects] {len(target_pool)} targets + {len(distractor_pool)} distractors")

    if len(target_pool) < 1:
        raise ValueError("No target-role objects found.")
    if len(target_pool) + len(distractor_pool) < args.n_objects:
        raise ValueError(f"Need ≥{args.n_objects} objects but pool has "
                         f"{len(target_pool) + len(distractor_pool)}.")

    # ── Load method-specific models ──
    models_dict = {}

    if args.method == "claro":
        from claro.perception import (
            load_molmo_model, load_sam3_model, load_roborefer_model,
            set_pointing_backend,
        )
        from claro.actions import set_finger_offset, set_num_pc_points

        print("\nLoading perception models...")
        if args.pointing_model == "roborefer":
            molmo_processor, molmo_model = load_roborefer_model()
        elif args.pointing_model == "molmo":
            molmo_processor, molmo_model = load_molmo_model()
        else:
            molmo_processor = molmo_model = None
            print(f"  Using VLM pointer: {args.pointing_vlm_model}")

        set_pointing_backend(
            args.pointing_model,
            vlm_model_name=args.pointing_vlm_model if args.pointing_model == "vlm" else "",
        )

        print("Loading SAM3 model...")
        sam_model = load_sam3_model()

        # Ablation: graspnet replaces GraspGen with GraspNet (same as ThinkGrasp)
        graspgen_sampler = None
        graspnet_model = None
        if getattr(args, "ablation", None) == "graspnet":
            from thinkgrasp.grasp_detetor import Graspnet
            print("Loading GraspNet (ablation: graspnet)...")
            graspnet_model = Graspnet()
        else:
            from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
            print(f"Loading GraspGen from {args.graspgen_config}...")
            _gg_cfg = load_grasp_cfg(args.graspgen_config)
            graspgen_sampler = GraspGenSampler(_gg_cfg)
            set_finger_offset(0.0)
            set_num_pc_points(args.num_pc_points)
        print("All models loaded.\n")

        models_dict = {
            "molmo_processor": molmo_processor,
            "molmo_model": molmo_model,
            "sam_model": sam_model,
            "graspgen_sampler": graspgen_sampler,
            "graspnet_model": graspnet_model,
        }

    elif args.method == "owg":
        import torch
        if args.segmentation_model == "sam":
            from owg.markers.segmentor import SegmentAnythingMarkGenerator
            from PIL import Image as _PILImage
            _device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"\nLoading original SAM (facebook/sam-vit-huge) on {_device}...")
            _sam_generator = SegmentAnythingMarkGenerator(device=_device)

            # Wrap to match SAM3Segmentator interface (returns dict with 'sam_masks')
            class _SAMAdapter:
                def __init__(self, generator):
                    self._gen = generator
                def predict(self, image_np, half=False, conf=0.25, verbose=False):
                    pil_img = _PILImage.fromarray(image_np)
                    detections = self._gen.generate(pil_img)
                    if detections.mask is not None and len(detections.mask) > 0:
                        masks = detections.mask.astype(bool)
                    else:
                        masks = np.empty((0, image_np.shape[0], image_np.shape[1]), dtype=bool)
                    return {"sam_masks": masks}

            sam_model = _SAMAdapter(_sam_generator)
            print("SAM model loaded (adapted to SAM3 interface).\n")
        else:
            from owg.sam3_segmentator import SAM3Segmentator
            print("\nLoading SAM3 model...")
            sam_model = SAM3Segmentator()
            print("SAM3 model loaded.\n")

        models_dict = {
            "sam_model": sam_model,
            "segmentation_model": args.segmentation_model,
        }

    elif args.method == "thinkgrasp":
        import ray
        import torch
        from third_party.langsam.langsam_actor import LangSAM
        from thinkgrasp.grasp_detetor import Graspnet

        graspnet_model = Graspnet()

        if not ray.is_initialized():
            # Each worker subprocess gets its own Ray instance.
            # num_gpus must be integer for ray.init; fractional alloc goes on actor.
            ray.init(num_gpus=1, ignore_reinit_error=True, log_to_driver=False)

        use_gpu = torch.cuda.is_available()
        actor_options = {"num_gpus": 0.3 if use_gpu else 0}
        _sam_ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth")
        langsam_model = LangSAM.options(**actor_options).remote(
            sam_type="vit_h", ckpt_path=_sam_ckpt, use_gpu=use_gpu)
        print("ThinkGrasp models loaded.\n")

        models_dict = {
            "langsam_model": langsam_model,
            "graspnet_model": graspnet_model,
        }

    elif args.method == "unograsp":
        import torch
        from unograsp.model import UnoGraspModel
        from thinkgrasp.grasp_detetor import Graspnet
        from tools import load_sam3_model

        _uno_cfg = BENCHMARK_CFG.get("unograsp", {})
        _model_path = _uno_cfg.get(
            "model_path",
            "checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small"
        )

        unograsp_model = UnoGraspModel(model_path=_model_path)
        sam_model = load_sam3_model()
        graspnet_model = Graspnet()
        print("UnoGrasp models loaded (VLM + SAM3 + GraspNet).\n")

        models_dict = {
            "unograsp_model": unograsp_model,
            "sam_model": sam_model,
            "graspnet_model": graspnet_model,
        }

    elif args.method == "unograsp_gsam":
        import torch
        from unograsp.model import UnoGraspModel
        from unograsp.grounded_sam import GroundedSAM
        from thinkgrasp.grasp_detetor import Graspnet

        _uno_cfg = BENCHMARK_CFG.get("unograsp", {})
        _model_path = _uno_cfg.get(
            "model_path",
            "checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small"
        )

        unograsp_model = UnoGraspModel(model_path=_model_path)
        grounded_sam_model = GroundedSAM()
        graspnet_model = Graspnet()
        print("UnoGrasp-GSAM models loaded (VLM + GroundedSAM + GraspNet).\n")

        models_dict = {
            "unograsp_model": unograsp_model,
            "grounded_sam_model": grounded_sam_model,
            "graspnet_model": graspnet_model,
        }

    elif args.method == "graspgen_naive":
        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
        from tools import load_sam3_model
        from claro.actions import set_finger_offset, set_num_pc_points

        print(f"Loading GraspGen from {args.graspgen_config}...")
        _gg_cfg = load_grasp_cfg(args.graspgen_config)
        graspgen_sampler = GraspGenSampler(_gg_cfg)
        set_finger_offset(0.0)
        set_num_pc_points(args.num_pc_points)

        print("Loading SAM3 model...")
        sam_model = load_sam3_model()
        print("GraspGen-Naive models loaded (GraspGen + SAM3).\n")

        models_dict = {
            "graspgen_sampler": graspgen_sampler,
            "sam_model": sam_model,
        }

    elif args.method == "oracle_tools":
        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
        from tools import (
            load_molmo_model, load_sam3_model, load_roborefer_model,
            set_pointing_backend,
        )
        from claro.actions import set_finger_offset, set_num_pc_points
        import torch

        # Load pointing model (same as CLARO)
        if args.pointing_model == "roborefer":
            molmo_processor, molmo_model = load_roborefer_model()
        elif args.pointing_model == "molmo":
            molmo_processor, molmo_model = load_molmo_model()
        else:
            molmo_processor = molmo_model = None
            print(f"  Using VLM pointer: {args.pointing_vlm_model}")

        set_pointing_backend(
            args.pointing_model,
            vlm_model_name=args.pointing_vlm_model if args.pointing_model == "vlm" else "",
        )

        # Load GraspGen
        print(f"Loading GraspGen from {args.graspgen_config}...")
        _gg_cfg = load_grasp_cfg(args.graspgen_config)
        graspgen_sampler = GraspGenSampler(_gg_cfg)
        set_finger_offset(0.0)
        set_num_pc_points(args.num_pc_points)

        # Load SAM3
        print("Loading SAM3 model...")
        sam_model = load_sam3_model()
        print("Oracle-Tools models loaded (pointer + SAM3 + GraspGen).\n")

        models_dict = {
            "molmo_processor": molmo_processor,
            "molmo_model": molmo_model,
            "graspgen_sampler": graspgen_sampler,
            "sam_model": sam_model,
        }

    elif args.method == "robodex_vlm":
        from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
        from tools import load_sam3_model
        from claro.actions import set_finger_offset, set_num_pc_points
        import torch
        import ray

        # Load LangSAM (reuse ThinkGrasp's Ray actor)
        if not ray.is_initialized():
            ray.init(num_gpus=1, ignore_reinit_error=True, log_to_driver=False)
        from third_party.langsam.langsam_actor import LangSAM
        use_gpu = torch.cuda.is_available()
        actor_options = {"num_gpus": 0.3 if use_gpu else 0}
        _sam_ckpt = os.path.expanduser("~/.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth")
        langsam_actor = LangSAM.options(**actor_options).remote(
            sam_type="vit_h", ckpt_path=_sam_ckpt, use_gpu=use_gpu)
        print("LangSAM actor created.")

        # Load GraspGen
        print(f"Loading GraspGen from {args.graspgen_config}...")
        _gg_cfg = load_grasp_cfg(args.graspgen_config)
        graspgen_sampler = GraspGenSampler(_gg_cfg)
        set_finger_offset(0.0)
        set_num_pc_points(args.num_pc_points)

        # Load SAM3 (for re-perception during grasp retries)
        print("Loading SAM3 model...")
        sam_model = load_sam3_model()
        print("RoboDexVLM models loaded (LangSAM + GraspGen + SAM3).\n")

        # Determine VLM model from config
        _robodex_cfg = BENCHMARK_CFG.get("robodex_vlm", {})
        _robodex_model = _robodex_cfg.get("vlm_model", "openai/openai/gpt-5.4")
        if args.model_name != DEFAULT_MODEL:
            _robodex_model = args.model_name

        models_dict = {
            "langsam_actor": langsam_actor,
            "graspgen_sampler": graspgen_sampler,
            "sam_model": sam_model,
            "robodex_vlm_model": _robodex_model,
        }

    # ── Create output directory ──
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        save_dir = args.output_dir
    else:
        save_dir = f"rollouts/{args.method}_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    results_path = os.path.join(save_dir, "results.jsonl")

    # Save run config
    run_config = vars(args)
    run_config["timestamp"] = timestamp
    run_config["base_seed"] = base_seed
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    # ── Episode range ──
    if args.episodes:
        ep_range = [int(x) for x in args.episodes.split(",")]
    elif args.only_ep is not None:
        ep_range = [args.only_ep]
    else:
        ep_range = list(range(args.n_episodes))

    results = []
    _episodes_completed = 0
    _max_eps_per_sub = args.max_eps_per_subprocess or 0

    # ── Episode loop ──
    for ep in ep_range:
        start_time = time.time()
        demo = None

        try:
            episode_seed = base_seed + 1000 * ep
            ep_rng = random.Random(episode_seed)
            n_objects = int(args.n_objects)

            # Clutter level presets
            clutter_two_pass = bool(args.two_pass_spawn)
            clutter_basket_scale = 1.0
            if args.clutter_level == "low":
                n_objects = ep_rng.randint(7, 10)
                clutter_basket_scale = 1.5
                clutter_two_pass = False
            elif args.clutter_level == "medium":
                n_objects = ep_rng.randint(10, 12)
                clutter_basket_scale = 1.0
                clutter_two_pass = False
            elif args.clutter_level == "high":
                n_objects = 15
                clutter_basket_scale = 1.0
                clutter_two_pass = True

            # Select objects
            chosen_target = ep_rng.choice(target_pool)
            n_distractors = n_objects - 1
            chosen_distractors = ep_rng.sample(
                distractor_pool, k=min(n_distractors, len(distractor_pool)))
            all_entries = [chosen_target] + chosen_distractors
            scene_obj_names = [e["name"] for e in all_entries]
            scene_obj_folders = [e["obj_folder"] for e in all_entries]

            random.seed(episode_seed)
            np.random.seed(episode_seed)

            # Episode directory
            safe_target = chosen_target["name"].replace(" ", "_")[:30]
            ep_dirname = f"ep_{ep:03d}_grasp_{safe_target}"
            ep_dir = os.path.join(save_dir, ep_dirname)
            os.makedirs(ep_dir, exist_ok=True)

            with open(os.path.join(ep_dir, "selected_objects.json"), "w") as f:
                json.dump({
                    "episode": ep,
                    "episode_seed": episode_seed,
                    "target": chosen_target,
                    "distractors": [d["name"] for d in chosen_distractors],
                    "scene_obj_names": scene_obj_names,
                    "scene_obj_folders": scene_obj_folders,
                }, f, indent=2)

            # Spawn with retries
            _MAX_SPAWN_RETRIES = 3
            target_obj_id = None

            for _spawn_attempt in range(1, _MAX_SPAWN_RETRIES + 1):
                _spawn_seed = int(episode_seed) + (_spawn_attempt - 1) * 7
                cfg.seed = _spawn_seed
                cfg.n_objects = n_objects

                demo = create_environment(
                    cfg, args, scene_obj_names, scene_obj_folders,
                    episode_seed, ep_rng, clutter_two_pass, clutter_basket_scale)

                if models_dict.get("graspgen_sampler"):
                    demo.graspgen_sampler = models_dict["graspgen_sampler"]
                
                if models_dict.get("sam_model"):
                    demo.sam3_segmentator = models_dict["sam_model"]

                if models_dict.get("langsam_model"):
                    demo.langsam_model = models_dict["langsam_model"]

                if models_dict.get("graspnet_model"):
                    demo.graspnet_model = models_dict["graspnet_model"]

                # Load policy for OWG/ThinkGrasp
                if args.method in ("owg", "thinkgrasp"):
                    if args.method == "thinkgrasp":
                        # Use benchmark config model_name, or CLI override
                        _tg_model = BENCHMARK_CFG.get("thinkgrasp", {}).get("model_name", "gpt-5.4")
                        if args.model_name != DEFAULT_MODEL:
                            _tg_model = args.model_name
                        demo._thinkgrasp_model_name = _tg_model
                    demo.load_policy()

                # Override OWG policy model_name from benchmark config / CLI
                if args.method == "owg" and hasattr(demo, "policy"):
                    _owg_model = args.model_name
                    if _owg_model == DEFAULT_MODEL and "owg" in BENCHMARK_CFG:
                        _owg_model = BENCHMARK_CFG["owg"].get("model_name", _owg_model)
                    for _prompter in [demo.policy.grounder, demo.policy.planner]:
                        _prompter.request_config["model_name"] = _owg_model
                    if demo.policy.use_grasp_ranker:
                        demo.policy.grasp_ranker.request_config["model_name"] = _owg_model

                if args.renderer == "blender":
                    setup_blender_rendering(demo, args, episode_seed,
                                            args.worker_id)

                settle_scene(demo, args)

                # Find target
                target_display_name = chosen_target["name"]
                for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                    if oname == target_display_name:
                        target_obj_id = oid
                        break

                if target_obj_id is not None:
                    break

                if _spawn_attempt < _MAX_SPAWN_RETRIES:
                    print(f"  ⚠ Target '{target_display_name}' fell off — "
                          f"respawning ({_spawn_attempt}/{_MAX_SPAWN_RETRIES})")
                    _safe_close_demo(demo)
                    demo = None
                    _free_gpu_memory()

            if target_obj_id is None:
                print(f"  ⚠ Target not found after retries — skipping ep {ep}")
                with open(results_path, "a") as rf:
                    rf.write(json.dumps({
                        "episode": ep, "status": "skipped",
                        "skip_reason": "target_not_in_scene",
                        "target_name": target_display_name,
                    }) + "\n")
                _safe_close_demo(demo)
                demo = None
                _free_gpu_memory()
                continue

            # Compute occlusion
            _, occ_stats = demo.pick_most_occluded_target()
            target_occ = occ_stats.get("occlusion", {}).get(target_obj_id, 0.0)

            # Categorize clutter based on measured occlusion
            clutter_category = ("low" if target_occ <= args.occlusion_threshold
                                else "high")

            # Capture settled segmentation
            _, _, settled_seg = demo.env.camera.get_cam_img_pybullet()

            # Paths
            stem = f"ep_{ep:03d}_grasp_{safe_target}"
            base_path = os.path.join(ep_dir, stem)
            log_path = os.path.join(ep_dir, f"{stem}_log.log")

            # ── Generate task instruction ──
            if args.diverse_prompts and _diverse_templates:
                # Deterministic template selection based on episode seed
                _tmpl_rng = random.Random(episode_seed)
                _tmpl = _tmpl_rng.choice(_diverse_templates)
                task_instruction = _tmpl.format(object=target_display_name)
            else:
                task_instruction = f"Grasp the \"{target_display_name}\""

            with open(os.path.join(ep_dir, f"{stem}_task.json"), "w") as f:
                json.dump({
                    "episode": ep,
                    "task": task_instruction,
                    "target_name": target_display_name,
                    "target_obj_id": int(target_obj_id),
                    "target_occlusion": round(target_occ, 3),
                    "clutter_category": clutter_category,
                    "n_objects": len(demo.env.obj_ids),
                    "episode_seed": episode_seed,
                    "diverse_prompts": args.diverse_prompts,
                }, f, indent=2)

            # ── Run the method ──
            with open(log_path, "w", encoding="utf-8") as log_file:
                tee_stdout = Tee(sys.__stdout__, log_file)
                tee_stderr = Tee(sys.__stderr__, log_file)

                with contextlib.redirect_stdout(tee_stdout), \
                     contextlib.redirect_stderr(tee_stderr):

                    print(f"\n{'='*60}")
                    print(f"  Episode {ep+1}/{args.n_episodes} [{args.method}]")
                    print(f"  Task: {task_instruction}")
                    print(f"  Target occlusion: {target_occ:.0%} → clutter={clutter_category}")
                    print(f"  Objects: {list(demo.env.obj_names)}")
                    print(f"  Seed: {episode_seed}")
                    print(f"{'='*60}")

                    # Pass diverse instruction to methods that use VLM queries
                    _task_instr = task_instruction if args.diverse_prompts else None

                    try:
                        if args.method == "claro":
                            record = run_episode_claro(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file,
                                task_instruction=_task_instr)
                    
                        elif args.method == "owg":
                            record = run_episode_owg(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file,
                                task_instruction=_task_instr)

                        elif args.method == "thinkgrasp":
                            record = run_episode_thinkgrasp(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file,
                                task_instruction=_task_instr)

                        elif args.method == "graspmas":
                            record = run_episode_graspmas(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        elif args.method == "unograsp":
                            record = run_episode_unograsp(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        elif args.method == "unograsp_gsam":
                            record = run_episode_unograsp_gsam(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        elif args.method == "graspgen_naive":
                            record = run_episode_graspgen_naive(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        elif args.method == "oracle_tools":
                            record = run_episode_oracle_tools(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        elif args.method == "robodex_vlm":
                            record = run_episode_robodex_vlm(
                                demo, target_display_name, target_obj_id,
                                base_path, args, models_dict,
                                initial_seg=settled_seg, log_file=log_file)

                        else:
                            raise ValueError(f"Unknown method: {args.method}")
                    except Exception as e:
                        print(f"  ✗ Episode crashed: {e}")
                        import traceback
                        traceback.print_exc()
                        record = {
                            "status": "error",
                            "task_success": False,
                            "target_name": target_display_name,
                            "total_vlm_steps": 0,
                            "manipulation_actions": 0,
                            "grasp_attempts": 0,
                            "grasp_successes": 0,
                            "push_attempts": 0,
                            "push_successes": 0,
                            "objects_removed": [],
                            "action_history": [],
                            "fail_reason": repr(e),
                        }

            # Enrich record
            record.update({
                "episode": int(ep),
                "episode_seed": int(episode_seed),
                "target_occlusion": round(target_occ, 3),
                "clutter_category": clutter_category,
                "model_name": args.model_name,
                "method": args.method,
                "pointing_model": args.pointing_model,
                "n_objects_in_scene": len(scene_obj_names),
                "ep_dir": ep_dir,
            })
            results.append(record)

            # Write to results.jsonl
            jsonl_record = {
                "episode": int(ep),
                "target_name": target_display_name,
                "target_occlusion": round(target_occ, 3),
                "clutter_category": clutter_category,
                "task_success": record.get("task_success", False),
                "grounding_hit": record.get("grounding_hit", False),
                "status": record.get("status"),
                "total_vlm_steps": record.get("total_vlm_steps"),
                "manipulation_actions": record.get("manipulation_actions", 0),
                "grasp_attempts": record.get("grasp_attempts", 0),
                "grasp_successes": record.get("grasp_successes", 0),
                "push_attempts": record.get("push_attempts", 0),
                "push_successes": record.get("push_successes", 0),
                "objects_removed": record.get("objects_removed", []),
                "model_name": args.model_name,
                "method": args.method,
                "episode_seed": int(episode_seed),
                "fail_reason": record.get("fail_reason"),
            }
            with open(results_path, "a") as f:
                f.write(json.dumps(jsonl_record) + "\n")
                f.flush()
                os.fsync(f.fileno())

            elapsed = time.time() - start_time
            icon = "✓" if record.get("task_success") else "✗"
            print(f"\n  {icon} ep={ep+1}/{args.n_episodes} | "
                  f"method={args.method} | "
                  f"target={target_display_name} ({target_occ:.0%} occ) | "
                  f"success={record.get('task_success')} | "
                  f"steps={record.get('total_vlm_steps')} | "
                  f"{elapsed:.1f}s")

        except Exception as _ep_exc:
            import traceback
            print(f"  ✗ Episode {ep} aborted: {_ep_exc}")
            traceback.print_exc()
            try:
                with open(results_path, "a") as _f:
                    _f.write(json.dumps({
                        "episode": int(ep), "status": "error",
                        "task_success": False,
                        "fail_reason": f"uncaught: {_ep_exc!r}",
                    }) + "\n")
            except Exception:
                pass

        finally:
            _safe_close_demo(demo)
            demo = None
            _free_gpu_memory()

            _episodes_completed += 1
            if (_max_eps_per_sub > 0
                    and _episodes_completed >= _max_eps_per_sub
                    and ep != ep_range[-1]):
                print(f"\n[worker-recycle] Completed {_episodes_completed} eps. Exiting.")
                sys.exit(0)

    # ── Summary ──
    n_total = len(results)
    n_success = sum(1 for r in results if r.get("task_success"))
    success_rate = (n_success / n_total * 100) if n_total else 0.0

    total_grasp_attempts = sum(r.get("grasp_attempts", 0) for r in results)
    total_grasp_successes = sum(r.get("grasp_successes", 0) for r in results)
    total_push_attempts = sum(r.get("push_attempts", 0) for r in results)
    total_push_successes = sum(r.get("push_successes", 0) for r in results)
    grasp_rate = (total_grasp_successes / total_grasp_attempts * 100) \
        if total_grasp_attempts else 0.0
    push_rate = (total_push_successes / total_push_attempts * 100) \
        if total_push_attempts else 0.0

    # Grounding SR: fraction of episodes where target was correctly grounded at least once
    n_grounding_hit = sum(1 for r in results if r.get("grounding_hit"))
    grounding_rate = (n_grounding_hit / n_total * 100) if n_total else 0.0

    # Avg manipulation actions (paper metric: "Action Steps")
    avg_actions = np.mean([r.get("manipulation_actions", 0) for r in results]) if results else 0

    # Clutter category breakdown
    low_results = [r for r in results if r.get("clutter_category") == "low"]
    high_results = [r for r in results if r.get("clutter_category") == "high"]
    n_low = len(low_results)
    n_high = len(high_results)
    low_success = sum(1 for r in low_results if r.get("task_success"))
    high_success = sum(1 for r in high_results if r.get("task_success"))
    low_rate = (low_success / n_low * 100) if n_low else 0.0
    high_rate = (high_success / n_high * 100) if n_high else 0.0

    print(f"\n{'='*60}")
    print(f"  BENCHMARK RESULTS")
    print(f"  Method: {args.method} | Episodes: {n_total} | Seed: {base_seed}")
    print(f"{'='*60}")
    print(f"")
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │  PAPER METRICS                              │")
    print(f"  ├─────────────────────┬───────────────────────┤")
    print(f"  │  Grounding SR       │  {n_grounding_hit:>3}/{n_total:<3} = {grounding_rate:>5.1f}%    │")
    print(f"  │  Grasping SR        │  {total_grasp_successes:>3}/{total_grasp_attempts:<3} = {grasp_rate:>5.1f}%    │")
    print(f"  │  Task SR            │  {n_success:>3}/{n_total:<3} = {success_rate:>5.1f}%    │")
    print(f"  │  Avg Action Steps   │  {avg_actions:>5.1f}                │")
    print(f"  └─────────────────────┴───────────────────────┘")
    print(f"")
    print(f"  Clutter Breakdown (threshold={args.occlusion_threshold:.0%}):")
    print(f"    Low  (occ ≤ {args.occlusion_threshold:.0%}): "
          f"{low_success}/{n_low} = {low_rate:.1f}%  ({n_low} episodes)")
    print(f"    High (occ > {args.occlusion_threshold:.0%}): "
          f"{high_success}/{n_high} = {high_rate:.1f}%  ({n_high} episodes)")
    if total_push_attempts:
        print(f"")
        print(f"  Pushes: {total_push_successes}/{total_push_attempts} = {push_rate:.1f}%")
    print(f"{'='*60}")

    summary = {
        "method": args.method,
        "model": args.model_name,
        "seed": base_seed,
        "n_total": n_total,
        "grounding_sr": round(grounding_rate, 2),
        "grasping_sr": round(grasp_rate, 2),
        "task_sr": round(success_rate, 2),
        "avg_action_steps": round(float(avg_actions), 2),
        "n_success": n_success,
        "n_grounding_hit": n_grounding_hit,
        "total_grasp_attempts": total_grasp_attempts,
        "total_grasp_successes": total_grasp_successes,
        "clutter_low_episodes": n_low,
        "clutter_low_success": low_success,
        "clutter_low_rate": round(low_rate, 2),
        "clutter_high_episodes": n_high,
        "clutter_high_success": high_success,
        "clutter_high_rate": round(high_rate, 2),
        "occlusion_threshold": args.occlusion_threshold,
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results: {results_path}")


if __name__ == "__main__":
    main()
