"""
demo.py — CLARO: VLM Agentic System for Open-Vocab Grasping
=============================================================

An agentic system that uses Gemini 3.1 Pro as a planner VLM to grasp
a specified target object in an extremely cluttered tabletop scene.

The agent uses conversational multi-turn interaction with tools:
  - perceive_scene      → rich YAML scene graph from VLM
  - perceive_find_object → precise grounding (pointing model + SAM3)
  - grasp_and_remove    → 6-DOF GraspGen grasp
  - push                → closed-gripper sweep

Success = target object ends up in the basket/tray (checked after every step).

Usage:
    PYTHONDONTWRITEBYTECODE=1 BLENDER=$HOME/blender/blender DISPLAY=:100 \\
    CUDA_VISIBLE_DEVICES=0 python demo.py --n_episodes 30

    # Single episode debugging:
    python demo.py --only_ep 0 --vis 1 --verbose 1
"""

import sys
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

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

sys.path.append(os.path.join(os.path.dirname(__file__), "third_party/graspgen"))

from owg_robot.ui import RobotEnvUI
from owg.utils.config import load_config

from models import (
    call_model, call_vlm, parse_vlm_response, VLM_MODEL_NAME,
    RateLimitError,
)
from ultralytics import SAM
from tools import (
    load_molmo_model, load_sam3_model, SAM3_WEIGHTS,
    load_roborefer_model, set_pointing_backend,
    perceive_scene, perceive_find_object,
    perceive_scene_v2, format_scene_graph_block, draw_scene_graph_overlay,
    draw_pointing_debug,
    load_prompt, format_marker_mapping,
    build_perception_meta,
    format_perception_yaml,
    mental_map_new,
    execute_grasp_and_remove, execute_push,
    set_finger_offset, set_num_pc_points, build_sam_occupancy,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_ACTIONS_PER_SCENE = 10
VIDEO_OUTPUT_FPS = 10
DEFAULT_MODEL = "gcp/google/gemini-3.1-pro-preview"


# ---------------------------------------------------------------------------
# Utility classes
# ---------------------------------------------------------------------------

class Tee:
    """Write to multiple file-like objects simultaneously."""
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        if not isinstance(data, str):
            data = str(data)
        for f in self.files:
            f.write(data)

    def flush(self):
        for f in self.files:
            f.flush()


def _free_gpu_memory() -> None:
    """Release cached GPU tensors + run Python GC + trim glibc heap."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _safe_close_demo(demo_obj) -> None:
    """Close a RobotEnvUI without letting teardown errors propagate."""
    if demo_obj is None:
        return
    try:
        demo_obj.close()
    except Exception as e:
        print(f"[WARN] demo.close() raised during cleanup: {e}")


def reencode_video(input_path: str, output_fps: int = VIDEO_OUTPUT_FPS):
    """Re-encode a video file at a lower framerate for easier viewing."""
    if not os.path.isfile(input_path):
        return
    tmp_path = input_path + ".tmp.mp4"
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, output_fps, (width, height))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
        cap.release()
        writer.release()
        os.replace(tmp_path, input_path)
    except Exception as e:
        print(f"[WARN] Failed to re-encode video {input_path}: {e}")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def check_target_in_basket(env, target_obj_id: int) -> bool:
    """Check if the target object is in the basket/tray using PyBullet AABB.

    Returns True if the target object's (x,y) position is within the
    tray's bounding box.
    """
    import pybullet as p
    try:
        # Check if target still exists in simulation
        pos, _ = p.getBasePositionAndOrientation(target_obj_id)
    except Exception:
        # Object may have been removed from sim (shouldn't happen, but safe)
        return False

    # Check against tray AABB
    try:
        aabb = p.getAABB(env.target_id, -1)
        x_min, x_max = aabb[0][0], aabb[1][0]
        y_min, y_max = aabb[0][1], aabb[1][1]
        x, y = pos[0], pos[1]
        return (x > x_min and x < x_max and y > y_min and y < y_max)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Agentic Grasping Loop (conversational)
# ---------------------------------------------------------------------------

def run_grasping_loop(
    demo: RobotEnvUI,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    molmo_processor,
    molmo_model,
    sam_model: SAM,
    graspgen_sampler=None,
    max_actions: int = MAX_ACTIONS_PER_SCENE,
    model_name: str = DEFAULT_MODEL,
    verbose: bool = True,
    log_file=None,
    initial_seg=None,
) -> dict:
    """
    Run the VLM-driven grasping loop for a single scene.

    The agent must grasp `target_name` and place it in the basket.
    Success is checked after every manipulation step.

    Returns:
        A result dict with keys: status, success, steps, actions_taken, etc.
    """
    ep_dir = os.path.dirname(base_path)
    os.makedirs(ep_dir, exist_ok=True)

    viz_dir = os.path.join(ep_dir, "vlm_steps")
    os.makedirs(viz_dir, exist_ok=True)

    # Load system prompt
    system_prompt_path = os.path.join(
        os.path.dirname(__file__), "prompts", "system_prompt.txt")
    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    # Conversation history
    conversation: list = []

    # State tracking
    action_history = []
    objects_removed = []
    actions_taken = 0
    grasp_attempts = 0
    grasp_successes = 0
    push_attempts = 0
    push_successes = 0
    total_steps = 0
    status = "fail"
    fail_reason = None
    task_success = False

    # Working memory
    last_tool = None
    failed_grasp_objects = set()

    # Perception state
    current_marker_map = {}
    current_labelled_img = None
    current_detections = []
    has_grounding = False
    latest_perception_meta = None
    current_scene_graph = None
    scene_graph_fresh = False

    # Perception-loop guard
    perception_calls_without_action = 0
    WARN_IDLE_PERCEPTIONS = 4
    MAX_IDLE_PERCEPTIONS = 6
    budget_rejections = 0
    MAX_BUDGET_REJECTIONS = 3

    PERCEPTION_TOOLS = {"perceive_scene", "perceive_find_object"}

    # Start video recording
    vid_path = f"{base_path}_video.mp4"
    demo.env.camera.start_recording(vid_path)

    def _log(msg: str):
        if log_file is not None:
            log_file.write(msg + "\n")
            log_file.flush()

    try:
        demo.env.reset_robot()
        obs = demo.update()

        # Recapture seg after reset
        if initial_seg is not None:
            _, _, initial_seg = demo.env.camera.get_cam_img_pybullet()

        # Save system prompt
        sys_prompt_path = os.path.join(viz_dir, "system_prompt.txt")
        with open(sys_prompt_path, "w", encoding="utf-8") as spf:
            spf.write(system_prompt)

        max_total_steps = max_actions * 3 + 5

        while total_steps < max_total_steps:
            total_steps += 1

            # Check success BEFORE acting (in case previous action succeeded)
            if actions_taken > 0:
                task_success = check_target_in_basket(demo.env, target_obj_id)
                if task_success:
                    status = "success"
                    if verbose:
                        print(f"  ✓✓ TARGET IN BASKET! Task completed at step {total_steps}.")
                    break

            # Capture image
            rgb, _depth_pb, _seg_fresh = demo.env.camera.get_cam_img()
            if initial_seg is not None and actions_taken == 0:
                seg_pb = initial_seg
            else:
                seg_pb = _seg_fresh

            # Build user message for this turn
            images_for_vlm = [rgb]
            remaining_budget = max_actions - actions_taken

            user_parts: List[str] = []

            if total_steps == 1:
                # First turn — state the task
                user_parts.append(
                    f"TASK: Grasp the \"{target_name}\" and place it in the basket.\n\n"
                    f"The attached image shows the INITIAL cluttered scene. "
                    f"The target object may be partially or fully occluded by other objects. "
                    f"Use perception and manipulation tools to find, expose, and grasp the target."
                )
            else:
                # Subsequent turns — surface the result of the previous tool
                last_action = action_history[-1] if action_history else {}
                lt = last_action.get("tool", last_tool or "(unknown)")
                ok = last_action.get("success")
                tool_result_lines = [f"== TOOL RESULT (step {total_steps - 1}) =="]
                tool_result_lines.append(
                    f"tool: {lt}  |  outcome: "
                    f"{'succeeded' if ok else 'failed' if ok is False else '—'}"
                )

                if lt == "perceive_scene":
                    if current_scene_graph is not None:
                        tool_result_lines.append(
                            "\nperceive_scene returned the following scene graph:")
                        tool_result_lines.append(
                            format_scene_graph_block(current_scene_graph))
                    else:
                        tool_result_lines.append(
                            "(scene graph parse failed — try again or proceed "
                            "with what you can see in the image.)")

                elif lt == "perceive_find_object":
                    if has_grounding and latest_perception_meta is not None:
                        tool_result_lines.append(
                            "\nperceive_find_object returned:")
                        tool_result_lines.append(
                            format_perception_yaml(latest_perception_meta))
                        tool_result_lines.append(
                            "Marker IDs above are valid for grasp_and_remove "
                            "/ push UNTIL the next manipulation succeeds.")
                    else:
                        q = last_action.get("object_name", "")
                        tool_result_lines.append(
                            f"\nperceive_find_object('{q}') → not_found. "
                            "The object is either occluded or absent from the "
                            "current view; consider clearing obstructors.")

                elif lt == "grasp_and_remove":
                    objn = last_action.get("object_name", "?")
                    if ok:
                        tool_result_lines.append(
                            f"\ngrasp_and_remove succeeded — '{objn}' has been "
                            "grasped and placed in the basket. The attached "
                            "image shows the resulting scene. Marker IDs are stale.")
                    else:
                        tool_result_lines.append(
                            f"\ngrasp_and_remove FAILED on '{objn}'. "
                            "Do NOT retry grasping this same object — "
                            "try push, remove a different obstructor, or "
                            "try a different approach.")

                elif lt == "push":
                    objn = last_action.get("object_name", "?")
                    direction = last_action.get("direction", "?")
                    dist = last_action.get("distance_cm", "?")
                    if ok:
                        tool_result_lines.append(
                            f"\npush({objn}, {direction}, {dist}cm) succeeded. "
                            "Objects may have shifted. Marker IDs are stale.")
                    else:
                        tool_result_lines.append(
                            f"\npush({objn}, {direction}, {dist}cm) FAILED. "
                            "Try a different direction or object.")

                elif lt == "error":
                    tool_result_lines.append(
                        "\n(your previous response could not be parsed as JSON; "
                        "please respond with a single valid JSON object.)")

                user_parts.append("\n".join(tool_result_lines))

                # Remind of the task
                user_parts.append(
                    f"REMINDER — TASK: Grasp the \"{target_name}\" and place it in the basket."
                )

            # Step info
            user_parts.append(
                f"== STEP INFO ==\n"
                f"Step {total_steps} | Budget: {remaining_budget} of "
                f"{max_actions} manipulation actions left (perception is free) "
                f"| Last tool: {last_tool or '(none)'}"
            )

            if remaining_budget <= 0:
                user_parts.append(
                    "⚠️  BUDGET EXHAUSTED — grasp_and_remove and push are "
                    "no longer available. You may only call perceive_scene "
                    "or perceive_find_object (but these won't help without "
                    "manipulation budget). The task has failed."
                )
                # Force termination
                fail_reason = "Manipulation budget exhausted without grasping target."
                break

            # Warn about failed grasps
            if failed_grasp_objects:
                obj_list = ", ".join(sorted(failed_grasp_objects))
                user_parts.append(
                    f"⚠️  GRASP FAILURES — the following have failed: {obj_list}. "
                    f"Do NOT retry them — try push or a different strategy."
                )

            # Perception-loop warning
            if perception_calls_without_action >= WARN_IDLE_PERCEPTIONS:
                remaining_perc = max(0, MAX_IDLE_PERCEPTIONS - perception_calls_without_action)
                user_parts.append(
                    f"⚠️  PERCEPTION WARNING — {perception_calls_without_action} "
                    f"perception calls without action. {remaining_perc} left "
                    f"before forced termination. Take a manipulation action!"
                )

            if perception_calls_without_action >= MAX_IDLE_PERCEPTIONS:
                fail_reason = (
                    f"Perception loop: {perception_calls_without_action} consecutive "
                    f"perception calls without manipulation. Terminating."
                )
                if verbose:
                    print(f"  [GUARD] {fail_reason}")
                break

            user_prompt = "\n\n".join(user_parts)

            # Save prompt + image
            step_prompt_path = os.path.join(viz_dir, f"step_{total_steps}_prompt.txt")
            with open(step_prompt_path, "w", encoding="utf-8") as pf:
                pf.write(user_prompt)
            img1_path = os.path.join(viz_dir, f"step_{total_steps}_img1.png")
            cv2.imwrite(img1_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            if verbose:
                print(f"\n── Step {total_steps} │ Actions: {actions_taken}/{max_actions} │ Last: {last_tool or 'none'} ──")

            _log(f"\n  [LOG] Step {total_steps}, prompt ({len(user_prompt)} chars)")
            _log(f"  ┌── USER PROMPT {'─'*50}")
            for line in user_prompt.splitlines():
                _log(f"  │ {line}")
            _log(f"  └{'─'*68}")

            # Call VLM
            vlm_response = call_vlm(
                images=images_for_vlm,
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                model_name=model_name,
                temperature=0.0,
                max_tokens=16384,
                extra_messages=conversation if conversation else None,
            )

            # Append to conversation
            conversation.append({
                "role": "user",
                "text": user_prompt,
                "images": [rgb],
            })
            conversation.append({
                "role": "assistant",
                "text": json.dumps(vlm_response, ensure_ascii=False),
                "images": [],
            })

            tool = vlm_response.get("tool", "error")
            reasoning = vlm_response.get("reasoning", "")

            if verbose:
                if tool == "error":
                    raw = vlm_response.get("raw_response", "(empty)")
                    print(f"  VLM → PARSE ERROR: {raw[:300]}")
                else:
                    print(f"  VLM → {tool}: {reasoning}")

            # Save response
            response_path = os.path.join(viz_dir, f"step_{total_steps}_response.json")
            with open(response_path, "w", encoding="utf-8") as f:
                json.dump(vlm_response, f, indent=2)

            _log(f"  ┌── VLM RESPONSE {'─'*49}")
            for rline in json.dumps(vlm_response, indent=2).splitlines():
                _log(f"  │ {rline}")
            _log(f"  └{'─'*68}")

            # ---- Handle tool calls ----

            if tool in PERCEPTION_TOOLS:
                perception_calls_without_action += 1

                if tool == "perceive_scene":
                    if verbose:
                        print("  Running scene-graph perception...")
                    scene_graph, labelled_img_sg, mm_sg, dets_sg = \
                        perceive_scene_v2(
                            rgb=rgb,
                            vlm_model_name=model_name,
                            sam_model=None,
                            verbose=verbose,
                        )
                    n_sg_objects = len(scene_graph.get("objects", []))
                    if n_sg_objects:
                        current_scene_graph = scene_graph
                        scene_graph_fresh = True
                        if verbose:
                            print(f"  ✓ Scene graph: {n_sg_objects} objects")
                        # Save scene graph
                        sg_path = os.path.join(viz_dir, f"step_{total_steps}_scene_graph.yaml")
                        try:
                            import yaml as _yaml
                            with open(sg_path, "w", encoding="utf-8") as sgf:
                                _yaml.safe_dump(scene_graph, sgf,
                                                default_flow_style=False,
                                                allow_unicode=True,
                                                sort_keys=False)
                        except Exception:
                            pass
                        # Debug overlay
                        try:
                            sg_overlay = draw_scene_graph_overlay(rgb, scene_graph)
                            sg_overlay_path = os.path.join(viz_dir, f"step_{total_steps}_img2.png")
                            cv2.imwrite(sg_overlay_path, cv2.cvtColor(sg_overlay, cv2.COLOR_RGB2BGR))
                        except Exception:
                            pass
                    else:
                        if verbose:
                            print(f"  ✗ Scene graph empty")

                    action_history.append({
                        "step_number": total_steps,
                        "tool": "perceive_scene",
                        "reasoning": reasoning,
                        "success": bool(n_sg_objects),
                        "n_objects_detected": n_sg_objects,
                    })

                elif tool == "perceive_find_object":
                    requested_name = vlm_response.get("object_name", "").strip()
                    if not requested_name:
                        action_history.append({
                            "step_number": total_steps,
                            "tool": "perceive_find_object",
                            "object_name": "",
                            "reasoning": reasoning,
                            "success": False,
                            "note": "No object_name provided.",
                        })
                        if verbose:
                            print("  ✗ perceive_find_object: no object_name")
                        last_tool = tool
                        continue

                    if verbose:
                        print(f"  Grounding: '{requested_name}'")
                    labelled_img, marker_map, detections, find_status = \
                        perceive_find_object(
                            rgb=rgb,
                            target_name=requested_name,
                            molmo_processor=molmo_processor,
                            molmo_model=molmo_model,
                            sam_model=sam_model,
                            verbose=verbose,
                            target_display_name=requested_name,
                        )
                    n_instances = len(detections) if detections else 0

                    if find_status == "found" and detections:
                        current_labelled_img = labelled_img
                        current_marker_map = marker_map
                        current_detections = detections
                        has_grounding = True
                        latest_perception_meta = build_perception_meta(
                            "find_object", marker_map, detections,
                            rgb.shape[:2],
                            query=requested_name, status=find_status)
                        if verbose:
                            print(f"  ✓ Grounded {n_instances} instance(s)")
                    else:
                        has_grounding = False
                        current_labelled_img = None
                        current_marker_map = {}
                        current_detections = []
                        latest_perception_meta = build_perception_meta(
                            "find_object", {}, [], rgb.shape[:2],
                            query=requested_name, status="not_found")
                        if verbose:
                            print(f"  ✗ '{requested_name}' not found")

                    action_history.append({
                        "step_number": total_steps,
                        "tool": "perceive_find_object",
                        "object_name": requested_name,
                        "reasoning": reasoning,
                        "success": find_status == "found",
                        "n_instances": n_instances,
                    })

                    # Save debug images
                    if current_detections:
                        pt_img = draw_pointing_debug(rgb, current_detections, current_marker_map)
                        pt_path = os.path.join(viz_dir, f"step_{total_steps}_point.png")
                        cv2.imwrite(pt_path, cv2.cvtColor(pt_img, cv2.COLOR_RGB2BGR))
                    if current_labelled_img is not None:
                        seg_path = os.path.join(viz_dir, f"step_{total_steps}_seg.png")
                        cv2.imwrite(seg_path, cv2.cvtColor(current_labelled_img, cv2.COLOR_RGB2BGR))

                last_tool = tool
                continue

            elif tool == "grasp_and_remove":
                if actions_taken >= max_actions:
                    budget_rejections += 1
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "grasp_and_remove",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "Budget exhausted.",
                    })
                    if budget_rejections >= MAX_BUDGET_REJECTIONS:
                        fail_reason = "Budget exhausted, VLM kept requesting actions."
                        break
                    last_tool = "grasp_and_remove"
                    continue

                if not has_grounding:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "grasp_and_remove",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "No grounding. Call perceive_find_object first.",
                    })
                    last_tool = "grasp_and_remove"
                    continue

                marker_id = vlm_response.get("object_id", None)
                if marker_id is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "grasp_and_remove",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "No object_id provided.",
                    })
                    last_tool = "grasp_and_remove"
                    continue

                marker_id = int(marker_id)
                obj_name_from_marker = current_marker_map.get(marker_id, None)
                if obj_name_from_marker is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "grasp_and_remove",
                        "object_id": marker_id,
                        "reasoning": reasoning,
                        "success": False,
                        "note": f"Marker ID {marker_id} not in current perception.",
                    })
                    last_tool = "grasp_and_remove"
                    continue

                # Find detection for this marker
                det_for_marker = None
                for det_i, det in enumerate(current_detections):
                    if det_i + 1 == marker_id:
                        det_for_marker = det
                        break

                # Match to PyBullet object via SAM mask overlap
                actual_obj_id = None
                actual_obj_name = obj_name_from_marker

                if det_for_marker is not None and "mask" in det_for_marker:
                    det_mask = det_for_marker["mask"]
                    seg = obs.get("seg", None)
                    if seg is not None:
                        best_overlap = 0
                        for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                            env_mask = (seg == oid)
                            overlap = int((det_mask & env_mask).sum())
                            if overlap > best_overlap:
                                best_overlap = overlap
                                actual_obj_id = oid
                                actual_obj_name = oname

                if actual_obj_id is None:
                    for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                        if obj_name_from_marker.lower().replace(" ", "_") in oname.lower():
                            actual_obj_id = oid
                            actual_obj_name = oname
                            break

                if actual_obj_id is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "grasp_and_remove",
                        "object_id": marker_id,
                        "object_name": obj_name_from_marker,
                        "reasoning": reasoning,
                        "success": False,
                        "note": "Could not match to env object.",
                    })
                    last_tool = "grasp_and_remove"
                    continue

                if verbose:
                    is_target = (actual_obj_id == target_obj_id)
                    tag = " [TARGET!]" if is_target else ""
                    print(f"  Grasping '{actual_obj_name}'{tag}...")

                # Execute grasp
                sam_mask = det_for_marker.get("mask") if det_for_marker else None
                grasp_success = False

                if sam_mask is not None and graspgen_sampler is not None:
                    demo.env.set_recording_motion(True)
                    grasp_result = execute_grasp_and_remove(
                        demo=demo,
                        obj_id=actual_obj_id,
                        sam_mask=sam_mask,
                        sam_model=sam_model,
                        graspgen_sampler=graspgen_sampler,
                        verbose=verbose,
                    )
                    grasp_success = grasp_result["success"]
                    demo.env.set_recording_motion(False)

                actions_taken += 1
                grasp_attempts += 1

                action_history.append({
                    "step_number": total_steps,
                    "tool": "grasp_and_remove",
                    "object_id": marker_id,
                    "object_name": actual_obj_name,
                    "actual_obj_id": actual_obj_id,
                    "is_target": (actual_obj_id == target_obj_id),
                    "reasoning": reasoning,
                    "success": grasp_success,
                })

                if grasp_success:
                    grasp_successes += 1
                    objects_removed.append((actual_obj_name, total_steps))
                    failed_grasp_objects.discard(actual_obj_name)
                    if verbose:
                        print(f"  ✓ Grasped! ({grasp_successes}/{grasp_attempts})")
                else:
                    failed_grasp_objects.add(actual_obj_name)
                    if verbose:
                        print(f"  ✗ Failed ({grasp_successes}/{grasp_attempts})")

                # Update observation
                demo.env.reset_robot()
                obs = demo.update()

                # Invalidate grounding
                has_grounding = False
                current_marker_map = {}
                current_labelled_img = None
                current_detections = []
                perception_calls_without_action = 0
                scene_graph_fresh = False
                initial_seg = None

                last_tool = "grasp_and_remove"
                continue

            elif tool == "push":
                if actions_taken >= max_actions:
                    budget_rejections += 1
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "Budget exhausted.",
                    })
                    if budget_rejections >= MAX_BUDGET_REJECTIONS:
                        fail_reason = "Budget exhausted, VLM kept requesting actions."
                        break
                    last_tool = "push"
                    continue

                if not has_grounding:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "No grounding. Call perceive_find_object first.",
                    })
                    last_tool = "push"
                    continue

                push_marker_id = vlm_response.get("object_id", None)
                push_direction = vlm_response.get("direction", "").strip().lower()
                push_distance_cm = vlm_response.get("distance_cm", None)

                if push_marker_id is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "reasoning": reasoning,
                        "success": False,
                        "note": "No object_id provided.",
                    })
                    last_tool = "push"
                    continue

                if push_direction not in ("left", "right", "up", "down"):
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "object_id": push_marker_id,
                        "reasoning": reasoning,
                        "success": False,
                        "note": f"Invalid direction '{push_direction}'.",
                    })
                    last_tool = "push"
                    continue

                push_marker_id = int(push_marker_id)
                push_obj_name = current_marker_map.get(push_marker_id, None)
                if push_obj_name is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "object_id": push_marker_id,
                        "reasoning": reasoning,
                        "success": False,
                        "note": f"Marker ID {push_marker_id} not found.",
                    })
                    last_tool = "push"
                    continue

                # Find detection
                push_det = None
                for det_i, det in enumerate(current_detections):
                    if det_i + 1 == push_marker_id:
                        push_det = det
                        break

                # Match to PyBullet object
                push_obj_id = None
                push_actual_name = push_obj_name
                if push_det is not None and "mask" in push_det:
                    push_det_mask = push_det["mask"]
                    push_seg = obs.get("seg", None)
                    if push_seg is not None:
                        best_ov = 0
                        for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                            ov = int((push_det_mask & (push_seg == oid)).sum())
                            if ov > best_ov:
                                best_ov = ov
                                push_obj_id = oid
                                push_actual_name = oname

                if push_obj_id is None:
                    for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                        if push_obj_name.lower().replace(" ", "_") in oname.lower():
                            push_obj_id = oid
                            push_actual_name = oname
                            break

                if push_obj_id is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "object_id": push_marker_id,
                        "object_name": push_obj_name,
                        "reasoning": reasoning,
                        "success": False,
                        "note": "Could not match to env object.",
                    })
                    last_tool = "push"
                    continue

                if verbose:
                    print(f"  Pushing '{push_actual_name}' {push_direction}...")

                push_target_mask = push_det.get("mask") if push_det else None
                if push_target_mask is None:
                    action_history.append({
                        "step_number": total_steps,
                        "tool": "push",
                        "object_id": push_marker_id,
                        "object_name": push_actual_name,
                        "direction": push_direction,
                        "reasoning": reasoning,
                        "success": False,
                        "note": "No SAM mask available.",
                    })
                    last_tool = "push"
                    continue

                push_occupancy = build_sam_occupancy(
                    current_detections, push_target_mask.shape[:2])

                demo.env.set_recording_motion(True)
                push_result = execute_push(
                    demo=demo,
                    obj_id=push_obj_id,
                    direction=push_direction,
                    target_mask=push_target_mask,
                    occupancy_mask=push_occupancy,
                    distance_cm=push_distance_cm,
                    verbose=verbose,
                )
                demo.env.set_recording_motion(False)

                actions_taken += 1
                push_attempts += 1
                push_success = push_result["success"]
                if push_success:
                    push_successes += 1

                action_history.append({
                    "step_number": total_steps,
                    "tool": "push",
                    "object_id": push_marker_id,
                    "object_name": push_actual_name,
                    "direction": push_direction,
                    "distance_cm": push_result.get("distance_cm"),
                    "reasoning": reasoning,
                    "success": push_success,
                })

                if verbose:
                    if push_success:
                        print(f"  ✓ Pushed ({actions_taken}/{max_actions})")
                    else:
                        print(f"  ✗ Push failed ({actions_taken}/{max_actions})")

                # Update observation
                demo.env.reset_robot()
                obs = demo.update()

                # Invalidate grounding
                has_grounding = False
                current_marker_map = {}
                current_labelled_img = None
                current_detections = []
                perception_calls_without_action = 0
                scene_graph_fresh = False
                initial_seg = None

                last_tool = "push"
                continue

            elif tool == "error":
                action_history.append({
                    "step_number": total_steps,
                    "tool": "error",
                    "note": "VLM response could not be parsed as JSON.",
                })
                last_tool = "error"
                continue

            else:
                # Unknown tool (e.g. answer_question — not valid in CLARO)
                action_history.append({
                    "step_number": total_steps,
                    "tool": tool,
                    "reasoning": reasoning,
                    "success": False,
                    "note": f"Unknown tool '{tool}'. Use perceive_scene, "
                            f"perceive_find_object, grasp_and_remove, or push.",
                })
                last_tool = tool
                continue

        else:
            fail_reason = f"Maximum steps exceeded ({total_steps})."

        # Final success check
        if not task_success:
            task_success = check_target_in_basket(demo.env, target_obj_id)
            if task_success:
                status = "success"

    finally:
        demo.env.camera.stop_recording()
        reencode_video(vid_path)

    if status != "success":
        if fail_reason is None:
            fail_reason = "Episode ended without grasping the target."
        if verbose:
            print(f"\n  ── FAILED: {fail_reason}")

    return {
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "target_obj_id": int(target_obj_id),
        "total_vlm_steps": total_steps,
        "manipulation_actions": actions_taken,
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": push_attempts,
        "push_successes": push_successes,
        "objects_removed": [name for name, _ in objects_removed],
        "action_history": action_history,
        "fail_reason": fail_reason,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="CLARO: VLM Agentic System for Open-Vocab Grasping"
    )
    p.add_argument("--n_episodes", type=int, default=50,
                   help="Number of grasping episodes.")
    p.add_argument("--n_objects", type=int, default=15,
                   help="Number of objects to spawn per scene.")
    p.add_argument("--vis", type=int, default=1,
                   help="Enable Blender visualization (1=on, 0=off).")
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument("--asset_path", type=str,
                   default="./owg_robot/assets",
                   help="Path to object asset directory (parent of unified_objects/ and dtc_objects/).")
    p.add_argument("--annotations", type=str,
                   default="./owg_robot/assets/object_annotations_eval.json",
                   help="Path to object annotations JSON (eval set).")
    p.add_argument("--max_actions", type=int, default=MAX_ACTIONS_PER_SCENE,
                   help="Maximum manipulation actions per episode (budget).")
    p.add_argument("--model_name", type=str, default=DEFAULT_MODEL,
                   help="Planner VLM model name.")
    p.add_argument("--pointing_model", type=str, default="vlm",
                   choices=["roborefer", "molmo", "vlm"],
                   help="Pointing/grounding model.")
    p.add_argument("--pointing_vlm_model", type=str,
                   default=DEFAULT_MODEL,
                   help="VLM model for pointing when --pointing_model=vlm.")
    p.add_argument("--renderer", type=str, default="blender",
                   choices=["pybullet", "blender"])
    p.add_argument("--random_table_texture", type=int, default=1, choices=[0, 1])
    p.add_argument("--lighting_mode", type=str, default="easy",
                   choices=["easy", "hard"])
    p.add_argument("--use_planes", type=int, default=1, choices=[0, 1],
                   help="Constrain objects with invisible tilted planes during spawn.")
    p.add_argument("--graspgen_config", type=str,
                   default="checkpoints/graspgen/graspgen_robotiq_2f_140.yml")
    p.add_argument("--num_pc_points", type=int, default=4000)
    p.add_argument("--seed", type=int, default=None,
                   help="Master seed for reproducibility.")
    p.add_argument("--only_ep", type=int, default=None,
                   help="Run only this episode index.")
    p.add_argument("--episodes", type=str, default=None,
                   help="Comma-separated episode indices to run.")
    p.add_argument("--max_eps_per_subprocess", type=int, default=0,
                   help="Max episodes before exit (for worker recycling).")
    p.add_argument("--output_dir", type=str, default=None,
                   help="Override output directory.")
    p.add_argument("--blender_port", type=int, default=9876)
    p.add_argument("--worker_id", type=int, default=None)
    p.add_argument("--save_blend_anim", type=int, default=0)
    p.add_argument("--two_pass_spawn", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    cfg = load_config("./config/pyb/env.yaml")
    if args.seed is not None:
        base_seed = int(args.seed)
    else:
        base_seed = random.randint(0, 2**31 - 1)
    cfg.seed = base_seed

    if args.vis is not None:
        cfg.policy.vis = bool(args.vis)

    cfg.n_objects = int(args.n_objects)

    print(f"\n{'='*60}")
    print(f"  CLARO: VLM Agentic Grasping")
    print(f"  Planner: {args.model_name}")
    print(f"  Pointer: {args.pointing_vlm_model}")
    print(f"  Episodes: {args.n_episodes} | Objects: {args.n_objects} | "
          f"Budget: {args.max_actions}")
    print(f"  Renderer: {args.renderer} | Seed: {base_seed}")
    print(f"{'='*60}")

    # Load annotations — only targets from eval set are task targets
    annotations_path = args.annotations
    if not os.path.isfile(annotations_path):
        raise FileNotFoundError(f"Annotations not found: {annotations_path}")

    with open(annotations_path, "r", encoding="utf-8") as f:
        all_annotations = json.load(f)

    # Split into target and distractor pools
    target_pool = [e for e in all_annotations if e.get("role") == "target"]
    distractor_pool = [e for e in all_annotations if e.get("role") == "distractor"]

    # Build obj_folder paths (source-aware)
    asset_dirs = {
        "unified": "./owg_robot/assets/unified_objects",
        "dtc": "./owg_robot/assets/dtc_objects",
    }
    for entry in target_pool + distractor_pool:
        source = entry.get("source", "unified")
        base_dir = asset_dirs.get(source, asset_dirs["unified"])
        entry["obj_folder"] = os.path.join(
            os.path.basename(base_dir) + "/" + entry["obj_name"])

    print(f"[objects] {len(target_pool)} targets + {len(distractor_pool)} distractors "
          f"= {len(target_pool) + len(distractor_pool)} total from eval set.")

    if len(target_pool) < 1:
        raise ValueError("No target-role objects found in annotations.")
    if len(target_pool) + len(distractor_pool) < args.n_objects:
        raise ValueError(f"Need ≥{args.n_objects} objects but pool has "
                         f"{len(target_pool) + len(distractor_pool)}.")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        save_dir = args.output_dir
    else:
        save_dir = f"rollouts/claro_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    results_path = os.path.join(save_dir, "results.jsonl")

    # Save run config
    run_config = vars(args)
    run_config["timestamp"] = timestamp
    run_config["base_seed"] = base_seed
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    # Load perception models
    print("\nLoading perception models...")
    if args.pointing_model == "roborefer":
        molmo_processor, molmo_model = load_roborefer_model()
    elif args.pointing_model == "molmo":
        molmo_processor, molmo_model = load_molmo_model()
    else:  # vlm
        molmo_processor = molmo_model = None
        print(f"  Using VLM pointer: {args.pointing_vlm_model}")

    set_pointing_backend(
        args.pointing_model,
        vlm_model_name=args.pointing_vlm_model if args.pointing_model == "vlm" else "",
    )

    print("Loading SAM3 model...")
    sam_model = load_sam3_model()

    # Load GraspGen
    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
    print(f"Loading GraspGen from {args.graspgen_config}...")
    _gg_cfg = load_grasp_cfg(args.graspgen_config)
    graspgen_sampler = GraspGenSampler(_gg_cfg)
    set_finger_offset(0.0)
    set_num_pc_points(args.num_pc_points)
    print("All models loaded.\n")

    # Episode range
    if args.episodes:
        ep_range = [int(x) for x in args.episodes.split(",")]
    elif args.only_ep is not None:
        ep_range = [args.only_ep]
    else:
        ep_range = list(range(args.n_episodes))

    results = []
    _episodes_completed = 0
    _max_eps_per_sub = args.max_eps_per_subprocess or 0

    for ep in ep_range:
        start_time = time.time()
        demo = None

        try:
            episode_seed = base_seed + 1000 * ep
            ep_rng = random.Random(episode_seed)
            n_objects = int(args.n_objects)

            # Select 1 target + (n_objects - 1) distractors
            # Target is chosen randomly from target_pool
            chosen_target = ep_rng.choice(target_pool)

            # Fill rest with distractors
            n_distractors = n_objects - 1
            chosen_distractors = ep_rng.sample(
                distractor_pool,
                k=min(n_distractors, len(distractor_pool))
            )

            all_entries = [chosen_target] + chosen_distractors
            # Shuffle spawn order — target should end up occluded
            # Place target FIRST so it settles at the bottom (gets buried)
            # Then distractors on top
            scene_obj_names = [e["name"] for e in all_entries]
            scene_obj_folders = [e["obj_folder"] for e in all_entries]

            # Seed global RNGs
            random.seed(episode_seed)
            np.random.seed(episode_seed)

            # Create episode directory
            safe_target = chosen_target["name"].replace(" ", "_")[:30]
            ep_dirname = f"ep_{ep:03d}_grasp_{safe_target}"
            ep_dir = os.path.join(save_dir, ep_dirname)
            os.makedirs(ep_dir, exist_ok=True)

            # Save selected objects
            with open(os.path.join(ep_dir, "selected_objects.json"), "w") as f:
                json.dump({
                    "episode": ep,
                    "episode_seed": episode_seed,
                    "target": chosen_target,
                    "distractors": [d["name"] for d in chosen_distractors],
                    "scene_obj_names": scene_obj_names,
                    "scene_obj_folders": scene_obj_folders,
                }, f, indent=2)

            # Create simulation
            cfg.seed = int(episode_seed)
            cfg.n_objects = n_objects

            _use_planes = bool(args.use_planes)
            demo = RobotEnvUI(
                cfg,
                selected_obj_names=scene_obj_names,
                selected_obj_folders=scene_obj_folders,
                asset_path=args.asset_path,
                use_basket=True,  # Always use basket in CLARO
                basket_scale=1.0,
                basket_wall_height=0.12,
                use_planes=_use_planes,
                two_pass_spawn=bool(args.two_pass_spawn),
            )

            if graspgen_sampler is not None:
                demo.graspgen_sampler = graspgen_sampler

            # Enable Blender rendering
            if args.renderer == "blender":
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
                _lighting = ("pybullet_match" if args.lighting_mode == "easy"
                             else "random_indoor_hdri")
                _blender_port = args.blender_port
                if args.worker_id is not None:
                    _blender_port = 9876 + args.worker_id
                demo.env.camera.enable_blender_rendering(
                    physics_client_id=demo.env.physicsClient,
                    engine="EEVEE",
                    lighting=_lighting,
                    random_table_texture=bool(args.random_table_texture),
                    add_directional_light=False,
                    port=_blender_port,
                    quiet=True,
                )

            # Remove containment walls
            if demo.env.has_containment_walls():
                demo.env.remove_containment_walls()
                _vis_saved = demo.env.vis
                demo.env.vis = False
                demo.env.wait_until_all_still(max_wait_epochs=2000)
                demo.env.vis = _vis_saved
                demo.env.remove_out_of_bounds_objs(width=0.8)
                demo.env.update_obj_states()

            # Find target object ID in simulation
            # Target was spawned first, so it should be env.obj_ids[0]
            # But verify by name match
            target_obj_id = None
            target_display_name = chosen_target["name"]
            for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
                if oname == target_display_name:
                    target_obj_id = oid
                    break

            if target_obj_id is None:
                # Target may have fallen off table
                print(f"  ⚠ Target '{target_display_name}' not found in scene — skipping ep {ep}")
                skip_record = {
                    "episode": ep,
                    "status": "skipped",
                    "skip_reason": "target_not_in_scene",
                    "target_name": target_display_name,
                }
                with open(results_path, "a") as rf:
                    rf.write(json.dumps(skip_record) + "\n")
                _safe_close_demo(demo)
                demo = None
                _free_gpu_memory()
                continue

            # Compute occlusion stats
            _, occ_stats = demo.pick_most_occluded_target()

            # Get target occlusion
            target_occ = occ_stats.get("occlusion", {}).get(target_obj_id, 0.0)

            # Capture definitive seg
            _, _, _settled_seg = demo.env.camera.get_cam_img_pybullet()

            # File paths
            stem = f"ep_{ep:03d}_grasp_{safe_target}"
            base_path = os.path.join(ep_dir, stem)
            log_path = os.path.join(ep_dir, f"{stem}_log.log")

            # Save task info
            with open(os.path.join(ep_dir, f"{stem}_task.json"), "w") as f:
                json.dump({
                    "episode": ep,
                    "task": f"Grasp the \"{target_display_name}\"",
                    "target_name": target_display_name,
                    "target_obj_id": int(target_obj_id),
                    "target_occlusion": round(target_occ, 3),
                    "n_objects": len(demo.env.obj_ids),
                    "episode_seed": episode_seed,
                }, f, indent=2)

            # Run the agentic grasping loop
            with open(log_path, "w", encoding="utf-8") as log_file:
                tee_stdout = Tee(sys.__stdout__, log_file)
                tee_stderr = Tee(sys.__stderr__, log_file)

                with contextlib.redirect_stdout(tee_stdout), \
                     contextlib.redirect_stderr(tee_stderr):

                    print(f"\n{'='*60}")
                    print(f"  Episode {ep+1}/{args.n_episodes}")
                    print(f"  Task: Grasp the \"{target_display_name}\"")
                    print(f"  Target occlusion: {target_occ:.0%}")
                    print(f"  Objects: {list(demo.env.obj_names)}")
                    print(f"  Seed: {episode_seed}")
                    print(f"{'='*60}")

                    try:
                        record = run_grasping_loop(
                            demo=demo,
                            target_name=target_display_name,
                            target_obj_id=target_obj_id,
                            base_path=base_path,
                            molmo_processor=molmo_processor,
                            molmo_model=molmo_model,
                            sam_model=sam_model,
                            graspgen_sampler=graspgen_sampler,
                            max_actions=args.max_actions,
                            model_name=args.model_name,
                            verbose=bool(args.verbose),
                            log_file=log_file,
                            initial_seg=_settled_seg,
                        )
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
                "model_name": args.model_name,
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
                "task_success": record.get("task_success", False),
                "status": record.get("status"),
                "total_vlm_steps": record.get("total_vlm_steps"),
                "manipulation_actions": record.get("manipulation_actions", 0),
                "grasp_attempts": record.get("grasp_attempts", 0),
                "grasp_successes": record.get("grasp_successes", 0),
                "push_attempts": record.get("push_attempts", 0),
                "push_successes": record.get("push_successes", 0),
                "objects_removed": record.get("objects_removed", []),
                "model_name": args.model_name,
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
                  f"target={target_display_name} ({target_occ:.0%} occ) | "
                  f"success={record.get('task_success')} | "
                  f"steps={record.get('total_vlm_steps')} | "
                  f"grasps={record.get('grasp_successes')}/{record.get('grasp_attempts')} | "
                  f"pushes={record.get('push_successes')}/{record.get('push_attempts')} | "
                  f"{elapsed:.1f}s")

        except Exception as _ep_exc:
            import traceback
            print(f"  ✗ Episode {ep} aborted: {_ep_exc}")
            traceback.print_exc()
            try:
                _crash_rec = {
                    "episode": int(ep),
                    "status": "error",
                    "task_success": False,
                    "fail_reason": f"uncaught: {_ep_exc!r}",
                }
                with open(results_path, "a") as _f:
                    _f.write(json.dumps(_crash_rec) + "\n")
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
                print(f"\n[worker-recycle] Completed {_episodes_completed} episodes. Exiting.")
                sys.exit(0)

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    n_total = len(results)
    n_success = sum(1 for r in results if r.get("task_success"))
    n_fail = sum(1 for r in results if r.get("status") == "fail")
    n_error = sum(1 for r in results if r.get("status") == "error")
    success_rate = (n_success / n_total * 100) if n_total else 0.0

    total_grasp_attempts = sum(r.get("grasp_attempts", 0) for r in results)
    total_grasp_successes = sum(r.get("grasp_successes", 0) for r in results)
    total_push_attempts = sum(r.get("push_attempts", 0) for r in results)
    total_push_successes = sum(r.get("push_successes", 0) for r in results)
    grasp_rate = (total_grasp_successes / total_grasp_attempts * 100) \
        if total_grasp_attempts else 0.0
    push_rate = (total_push_successes / total_push_attempts * 100) \
        if total_push_attempts else 0.0

    avg_steps = np.mean([r.get("total_vlm_steps", 0) for r in results]) if results else 0

    print(f"\n{'='*60}")
    print(f"  CLARO SUMMARY  ({n_total} episodes, {args.model_name})")
    print(f"{'='*60}")
    print(f"  Success Rate: {n_success}/{n_total} = {success_rate:.1f}%")
    print(f"  Avg Steps: {avg_steps:.1f}")
    if total_grasp_attempts:
        print(f"  Grasps: {total_grasp_successes}/{total_grasp_attempts} = {grasp_rate:.1f}%")
    if total_push_attempts:
        print(f"  Pushes: {total_push_successes}/{total_push_attempts} = {push_rate:.1f}%")
    if n_error:
        print(f"  Errors: {n_error}")
    print(f"{'='*60}")

    # Write summary
    summary = {
        "model": args.model_name,
        "n_total": n_total,
        "n_success": n_success,
        "success_rate": round(success_rate, 2),
        "avg_steps": round(avg_steps, 2),
        "manipulation": {
            "grasps": {
                "attempts": total_grasp_attempts,
                "successes": total_grasp_successes,
                "rate": round(grasp_rate, 2),
            },
            "pushes": {
                "attempts": total_push_attempts,
                "successes": total_push_successes,
                "rate": round(push_rate, 2),
            },
        },
        "n_fail": n_fail,
        "n_error": n_error,
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results: {results_path}")
    print(f"  Summary: {os.path.join(save_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
