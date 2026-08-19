"""RoboDexVLM closed-loop skill-library policy.

Implements the paper's architecture: VLM planner with replan + memory module,
executing a skill library (identify → grasp-pose → move → grasp → release).

Reference: Liu et al., "RoboDexVLM", IROS 2025 (arXiv 2503.01616).
"""

import os
import numpy as np
from typing import List, Tuple, Optional, Dict, Any

from robodex_vlm_baseline.skill_prompt import ROBODEX_SKILL_SYSTEM_PROMPT
from robodex_vlm_baseline.skill_parser import parse_skill_sequence
from robodex_vlm_baseline.utils import langsam_segment, graspgen_on_mask


# Maximum memory entries to include in VLM prompt (avoid context blowup)
_DEFAULT_MAX_MEMORY = 20


class RoboDexVLMPolicy:
    """Closed-loop VLM skill-library planner with replan and memory.

    Each iteration:
      1. Capture fresh RGB-D image
      2. Call VLM with skill-library prompt + memory → get skill sequence
      3. Execute skills sequentially; break on first failure → replan
      4. Repeat until success or budget exhausted
    """

    def __init__(
        self,
        model_name: str = "openai/openai/gpt-5.4",
        max_memory_entries: int = _DEFAULT_MAX_MEMORY,
        verbose: bool = True,
    ):
        self.model_name = model_name
        self.max_memory_entries = max_memory_entries
        self.verbose = verbose
        self.memory: List[Tuple[str, str, str]] = []  # (skill, arg, outcome)

    def reset(self):
        """Reset memory for a new episode."""
        self.memory = []

    def _build_user_prompt(self, target_name: str) -> str:
        """Build the user prompt with task description and memory."""
        header = (
            f'Task Description:\n'
            f'Grasp the "{target_name}" from the cluttered tabletop '
            f'and place it in the basket.\n\n'
        )

        if self.memory:
            # Include last N memory entries
            recent = self.memory[-self.max_memory_entries:]
            mem_lines = "\n".join(
                f"- {skill}({arg}): {outcome}" for skill, arg, outcome in recent
            )
            header += f"Memory of previous actions and outcomes:\n{mem_lines}\n\n"

        header += (
            "Analyze the current image and produce a skill sequence to "
            "complete the task. If the target object is occluded or blocked, "
            "you may first identify and grasp the blocking object to clear "
            "the path, then grasp the target."
        )
        return header

    def plan(self, rgb: np.ndarray, target_name: str) -> List[Tuple[str, Optional[str]]]:
        """Call VLM to get a skill sequence for the current state.

        Args:
            rgb: Current RGB observation (H, W, 3).
            target_name: Name of the target object.

        Returns:
            List of (skill_name, param) tuples.
        """
        from models import call_model

        user_prompt = self._build_user_prompt(target_name)

        if self.verbose:
            print(f"\n  [RoboDexVLM] Calling VLM planner ({self.model_name})...")
            if self.memory:
                print(f"  [RoboDexVLM] Memory: {len(self.memory)} entries "
                      f"(showing last {min(len(self.memory), self.max_memory_entries)})")

        response = call_model(
            images=[rgb],
            prompt=user_prompt,
            system_prompt=ROBODEX_SKILL_SYSTEM_PROMPT,
            model_name=self.model_name,
            temp=0.0,
            n_tokens=1024,
            disable_thinking=True,
        )

        if self.verbose:
            print(f"  [RoboDexVLM] VLM response: {response[:300]}")

        tasks = parse_skill_sequence(response)

        if self.verbose:
            if tasks:
                task_str = " → ".join(
                    f"{s}({a})" if a else s for s, a in tasks
                )
                print(f"  [RoboDexVLM] Parsed sequence: {task_str}")
            else:
                print(f"  [RoboDexVLM] ⚠ No valid skill sequence parsed!")

        return tasks


def run_robodex_vlm_episode(
    demo,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    langsam_actor,
    graspgen_sampler,
    sam_model,
    model_name: str = "openai/openai/gpt-5.4",
    max_actions: int = 10,
    max_memory_entries: int = _DEFAULT_MAX_MEMORY,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run one full RoboDexVLM episode.

    Args:
        demo: RobotEnvUI instance.
        target_name: Display name of target object.
        target_obj_id: PyBullet body ID of target.
        base_path: Path prefix for saving episode data.
        langsam_actor: Ray LangSAM actor for segmentation.
        graspgen_sampler: Loaded GraspGenSampler.
        model_name: VLM model name for planning.
        max_actions: Maximum manipulation actions (budget).
        max_memory_entries: Max memory entries in VLM prompt.
        verbose: Print diagnostics.

    Returns:
        Result dict with standard fields (task_success, status, etc.)
    """
    from tools import execute_grasp_and_remove
    from demo import check_target_in_basket

    env = demo.env
    camera = env.camera
    cam2rb = env.cam_to_robot_base

    policy = RoboDexVLMPolicy(
        model_name=model_name,
        max_memory_entries=max_memory_entries,
        verbose=verbose,
    )

    # Episode state
    manipulation_actions = 0  # only skill05 (grasp) counts
    grasp_attempts = 0
    grasp_successes = 0
    objects_removed = []
    action_history = []
    task_success = False
    status = "budget_exhausted"
    fail_reason = None
    grounding_hit = False
    planner_calls = 0
    max_planner_failures = 3  # abort after 3 consecutive empty plans

    consecutive_plan_failures = 0

    print(f"  [RoboDexVLM] Starting episode — budget={max_actions}, "
          f"model={model_name}")
    print(f"  [RoboDexVLM] Target: '{target_name}' (obj_id={target_obj_id})")

    while manipulation_actions < max_actions:
        # ── Check success before planning ──
        if check_target_in_basket(env, target_obj_id):
            task_success = True
            status = "success"
            print(f"  ✓ TARGET IN BASKET!")
            break

        # ── Get fresh observation ──
        env.reset_robot()
        env.dummy_simulation_steps(10)
        rgb, depth, seg = camera.get_cam_img()

        # ── VLM planning ──
        planner_calls += 1
        tasks = policy.plan(rgb, target_name)

        if not tasks:
            consecutive_plan_failures += 1
            policy.memory.append(("planner", "-", "FAIL: no valid skill sequence"))
            action_history.append({
                "step": planner_calls, "action": "plan", "result": "no_sequence",
            })
            if consecutive_plan_failures >= max_planner_failures:
                fail_reason = "planner_failure_3x"
                status = "planner_failure"
                print(f"  [RoboDexVLM] 3 consecutive plan failures — aborting.")
                break
            continue

        consecutive_plan_failures = 0

        # ── Execute skill sequence ──
        current_mask = None
        current_grasp_pose = None
        broke_early = False

        for skill_name, param in tasks:
            if manipulation_actions >= max_actions:
                broke_early = True
                break

            if skill_name == "generate_mask":  # skill01
                label = param or target_name
                print(f"  [RoboDexVLM] skill01: Identifying '{label}'...")

                current_mask = langsam_segment(
                    langsam_actor, rgb, label, verbose=verbose
                )

                if current_mask is None or current_mask.sum() < 20:
                    policy.memory.append(("skill01", label, "FAIL: no mask"))
                    action_history.append({
                        "step": planner_calls, "action": "skill01",
                        "label": label, "result": "no_mask",
                    })
                    broke_early = True
                    break

                # ── Grounding accuracy log ──
                best_obj_id = None
                best_overlap = 0
                for oid in env.obj_ids:
                    env_mask = (seg == oid)
                    overlap = int((current_mask & env_mask).sum())
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_obj_id = oid
                _is_target = (best_obj_id == target_obj_id)
                if _is_target:
                    grounding_hit = True
                print(f"  [GROUNDING] obj_id={best_obj_id}, "
                      f"target_obj_id={target_obj_id}, "
                      f"match={_is_target}, label='{label}'")

                policy.memory.append(("skill01", label, "OK"))
                action_history.append({
                    "step": planner_calls, "action": "skill01",
                    "label": label, "result": "found",
                    "matched_obj_id": best_obj_id,
                    "is_target": _is_target,
                })

            elif skill_name == "detect_grasp_pose":  # skill02
                print(f"  [RoboDexVLM] skill02: Generating grasp pose...")

                if current_mask is None:
                    policy.memory.append(("skill02", "-", "FAIL: no mask available"))
                    broke_early = True
                    break

                current_grasp_pose = graspgen_on_mask(
                    graspgen_sampler, camera, cam2rb, current_mask, verbose=verbose
                )

                if current_grasp_pose is None:
                    policy.memory.append(("skill02", "-", "FAIL: no valid grasp"))
                    action_history.append({
                        "step": planner_calls, "action": "skill02",
                        "result": "no_grasp",
                    })
                    broke_early = True
                    break

                policy.memory.append(("skill02", "-", "OK"))
                action_history.append({
                    "step": planner_calls, "action": "skill02",
                    "result": "ok",
                })

            elif skill_name == "move_to_target_pose":  # skill04
                print(f"  [RoboDexVLM] skill04: Moving to grasp pose...")
                # Movement is implicit in our grasp execution pipeline
                policy.memory.append(("skill04", "-", "OK"))

            elif skill_name == "grasp":  # skill05
                print(f"  [RoboDexVLM] skill05: Grasping...")

                if current_mask is None or current_grasp_pose is None:
                    policy.memory.append(
                        ("skill05", "-", "FAIL: no mask/pose available"))
                    broke_early = True
                    break

                # Use execute_grasp_and_remove which handles the full
                # pick-and-place pipeline (move → close → lift → tray → drop)
                # Determine which object we're grasping
                _grasp_obj_id = None
                _best_overlap = 0
                for oid in env.obj_ids:
                    env_mask = (seg == oid)
                    overlap = int((current_mask & env_mask).sum())
                    if overlap > _best_overlap:
                        _best_overlap = overlap
                        _grasp_obj_id = oid

                if _grasp_obj_id is None:
                    policy.memory.append(
                        ("skill05", "-", "FAIL: no object matched"))
                    broke_early = True
                    break

                # Execute the grasp using our standard pipeline
                env.set_recording_motion(True)
                grasp_result = execute_grasp_and_remove(
                    demo=demo,
                    obj_id=_grasp_obj_id,
                    sam_mask=current_mask.astype(np.uint8),
                    sam_model=sam_model,
                    graspgen_sampler=graspgen_sampler,
                    verbose=verbose,
                )
                env.set_recording_motion(False)

                manipulation_actions += 1
                grasp_attempts += 1

                if grasp_result.get("success"):
                    grasp_successes += 1
                    try:
                        obj_idx = env.obj_ids.index(_grasp_obj_id)
                        obj_name = env.obj_names[obj_idx]
                    except (ValueError, IndexError):
                        obj_name = f"obj_{_grasp_obj_id}"
                    objects_removed.append(obj_name)
                    policy.memory.append(("skill05", "-", f"OK: removed '{obj_name}'"))
                    print(f"    ✓ Grasp succeeded — '{obj_name}' removed")
                    action_history.append({
                        "step": planner_calls, "action": "skill05",
                        "obj_id": _grasp_obj_id, "obj_name": obj_name,
                        "is_target": (_grasp_obj_id == target_obj_id),
                        "result": "success",
                    })

                    # Check success immediately after grasp
                    if check_target_in_basket(env, target_obj_id):
                        task_success = True
                        status = "success"
                        print(f"  ✓ TARGET IN BASKET!")
                        break
                else:
                    policy.memory.append(("skill05", "-", "FAIL: grasp failed"))
                    print(f"    ✗ Grasp failed")
                    action_history.append({
                        "step": planner_calls, "action": "skill05",
                        "obj_id": _grasp_obj_id,
                        "is_target": (_grasp_obj_id == target_obj_id),
                        "result": "failed",
                    })
                    broke_early = True
                    break

                # Reset mask/pose for next skill in sequence
                current_mask = None
                current_grasp_pose = None

            elif skill_name == "release":  # skill06
                # Release is handled by execute_grasp_and_remove (drops at tray)
                policy.memory.append(("skill06", "-", "OK (handled by grasp pipeline)"))

            elif skill_name == "move_home":  # skill08
                print(f"  [RoboDexVLM] skill08: Moving home...")
                env.reset_robot()
                policy.memory.append(("skill08", "-", "OK"))

            elif skill_name in ("detect_release_pose", "rotate", "pull"):
                # Skills 03/07/09 — not applicable to retrieval-from-clutter
                policy.memory.append(
                    (skill_name, "-", "SKIPPED: not applicable to this task"))

        if task_success:
            break

        # If full sequence executed without success, log and replan
        if not broke_early and not task_success:
            policy.memory.append(
                ("planner", "-", "sequence completed but target not retrieved"))

    # ── Final success check ──
    if not task_success and check_target_in_basket(env, target_obj_id):
        task_success = True
        status = "success"
        print(f"  ✓ TARGET IN BASKET!")

    if task_success:
        print(f"\n  [RoboDexVLM] ✓ SUCCESS after {manipulation_actions} actions, "
              f"{planner_calls} VLM calls")
    else:
        if not fail_reason:
            fail_reason = "budget_exhausted"
        print(f"\n  [RoboDexVLM] ✗ FAILED — {manipulation_actions} actions, "
              f"{grasp_successes}/{grasp_attempts} grasps, "
              f"{planner_calls} VLM calls")

    return {
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "total_vlm_steps": planner_calls,
        "manipulation_actions": manipulation_actions,
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": objects_removed,
        "action_history": action_history,
        "fail_reason": fail_reason,
        "grounding_hit": grounding_hit,
    }
