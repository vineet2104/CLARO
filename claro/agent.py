"""
claro/agent.py — The CLARO agentic grasping loop.

ClaroAgent receives RGB-D observations and task descriptions,
decides on tool calls (perceive, grasp, push), and returns
structured action requests to the environment interface.

The environment is responsible for:
- Capturing RGB-D images
- Executing manipulation actions (grasp, push)
- Checking task success
- Recording video / blend files

This separation allows other methods (baselines) to use the same
environment interface with different decision-making logic.
"""

import json
import os
import cv2
import numpy as _np_json


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, _np_json.integer):
            return int(obj)
        if isinstance(obj, _np_json.floating):
            return float(obj)
        if isinstance(obj, _np_json.ndarray):
            return obj.tolist()
        return super().default(obj)
import numpy as np
from typing import Dict, List, Any, Optional, Tuple

from claro.models import call_vlm
from claro.perception import (
    perceive_scene_v2,
    perceive_find_object,
    build_perception_meta,
    format_perception_yaml,
    format_scene_graph_block,
    draw_scene_graph_overlay,
    draw_pointing_debug,
    build_sam_occupancy,
)
from claro.actions import execute_grasp_and_remove, execute_push
from claro.prompts import (
    load_system_prompt,
    format_tool_result,
    format_step_info,
    format_budget_warning,
    format_grasp_failure_warning,
    format_perception_loop_warning,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_ACTIONS_PER_SCENE = 10
WARN_IDLE_PERCEPTIONS = 4
MAX_IDLE_PERCEPTIONS = 6
MAX_BUDGET_REJECTIONS = 3
PERCEPTION_TOOLS = {"survey_scene", "locate_object"}


# ---------------------------------------------------------------------------
# CLARO Agent
# ---------------------------------------------------------------------------

class ClaroAgent:
    """
    The CLARO VLM-driven agent for cluttered scene grasping.

    The agent maintains conversation state and makes tool-call decisions
    based on RGB observations and tool results from the environment.

    Usage:
        agent = ClaroAgent(model_name="gcp/google/gemini-3.1-pro-preview",
                           target_name="ribbed candle",
                           max_actions=10)

        while not done:
            action = agent.step(rgb_image, seg_image, obs_dict)
            # Execute action in environment
            result = env.execute(action)
            agent.update_result(result)
    """

    def __init__(
        self,
        model_name: str,
        target_name: str,
        max_actions: int = MAX_ACTIONS_PER_SCENE,
        molmo_processor=None,
        molmo_model=None,
        sam_model=None,
        graspgen_sampler=None,
        graspnet_model=None,
        verbose: bool = True,
        log_dir: str = None,
        ablation: str = None,
        task_instruction: str = None,
    ):
        self.model_name = model_name
        self.target_name = target_name
        self.task_instruction = task_instruction  # diverse prompt override
        self.max_actions = max_actions
        self.molmo_processor = molmo_processor
        self.molmo_model = molmo_model
        self.sam_model = sam_model
        self.graspgen_sampler = graspgen_sampler
        self.graspnet_model = graspnet_model
        self.verbose = verbose
        self.log_dir = log_dir
        self.ablation = ablation  # one of: None, no_push, no_memory, no_feedback, graspnet, gpt5

        # Load system prompt (ablation: no_push uses alternate prompt)
        if self.ablation == "no_push":
            self.system_prompt = load_system_prompt("system_prompt_no_push.txt")
        else:
            self.system_prompt = load_system_prompt()

        # State
        self.conversation: List[dict] = []
        self.action_history: List[dict] = []
        self.objects_removed: List[Tuple[str, int]] = []
        self.actions_taken = 0
        self.grasp_attempts = 0
        self.grasp_successes = 0
        self.push_attempts = 0
        self.push_successes = 0
        self.total_steps = 0
        self.grounding_hit = False
        self.last_tool = None
        self.failed_grasp_objects: set = set()

        # Perception state
        self.current_marker_map: Dict[int, str] = {}
        self.current_labelled_img = None
        self.current_detections: List[dict] = []
        self.has_grounding = False
        self.latest_perception_meta = None
        self.current_scene_graph = None
        self.scene_graph_fresh = False

        # Guards
        self.perception_calls_without_action = 0
        self.budget_rejections = 0

        # Create log directory
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)

    @property
    def remaining_budget(self) -> int:
        return self.max_actions - self.actions_taken

    @property
    def is_budget_exhausted(self) -> bool:
        return self.remaining_budget <= 0

    @property
    def is_terminated(self) -> bool:
        """Check if agent should terminate (budget or guard limits)."""
        if self.is_budget_exhausted:
            return True
        if self.perception_calls_without_action >= MAX_IDLE_PERCEPTIONS:
            return True
        if self.budget_rejections >= MAX_BUDGET_REJECTIONS:
            return True
        return False

    @property
    def termination_reason(self) -> Optional[str]:
        if self.is_budget_exhausted:
            return "Action budget exhausted without grasping target."
        if self.perception_calls_without_action >= MAX_IDLE_PERCEPTIONS:
            return (f"Perception loop: {self.perception_calls_without_action} "
                    f"consecutive perception calls without manipulation.")
        if self.budget_rejections >= MAX_BUDGET_REJECTIONS:
            return "Action budget exhausted, VLM kept requesting actions."
        return None

    def build_user_prompt(self, rgb: np.ndarray) -> str:
        """Build the user prompt for the current step."""
        self.total_steps += 1
        user_parts: List[str] = []

        _task_str = self.task_instruction if self.task_instruction else f"Grasp the \"{self.target_name}\" and place it in the basket."

        if self.total_steps == 1:
            # First turn
            user_parts.append(
                f"TASK: {_task_str}\n\n"
                f"The attached image shows the INITIAL cluttered scene. "
                f"The target object may be partially or fully occluded by other objects. "
                f"Use perception and manipulation tools to find, expose, and grasp the target."
            )
        else:
            # Subsequent turns — surface tool result
            last_action = self.action_history[-1] if self.action_history else {}
            tool_name = last_action.get("tool", self.last_tool or "(unknown)")
            success = last_action.get("success")

            kwargs = {}
            if tool_name == "survey_scene":
                if self.current_scene_graph is not None:
                    kwargs["scene_graph_block"] = format_scene_graph_block(
                        self.current_scene_graph)
            elif tool_name == "locate_object":
                if self.has_grounding and self.latest_perception_meta is not None:
                    kwargs["perception_yaml"] = format_perception_yaml(
                        self.latest_perception_meta)
                kwargs["query"] = last_action.get("object_name", "")
            elif tool_name == "grasp":
                kwargs["object_name"] = last_action.get("object_name", "?")
            elif tool_name == "push":
                kwargs["object_name"] = last_action.get("object_name", "?")
                kwargs["direction"] = last_action.get("direction", "?")
                kwargs["distance_cm"] = last_action.get("distance_cm", "?")

            # Ablation: no_feedback — skip tool result block
            if self.ablation != "no_feedback":
                result_block = format_tool_result(
                    tool_name, success, self.total_steps - 1, **kwargs)
                user_parts.append(result_block)

            # Remind of task
            user_parts.append(
                f"REMINDER — TASK: {_task_str}"
            )

        # Step info
        user_parts.append(format_step_info(
            self.total_steps, self.remaining_budget,
            self.max_actions, self.last_tool))

        # Warnings
        if self.is_budget_exhausted:
            user_parts.append(format_budget_warning(self.max_actions))

        if self.failed_grasp_objects:
            user_parts.append(format_grasp_failure_warning(
                self.failed_grasp_objects))

        if self.perception_calls_without_action >= WARN_IDLE_PERCEPTIONS:
            user_parts.append(format_perception_loop_warning(
                self.perception_calls_without_action, MAX_IDLE_PERCEPTIONS))

        return "\n\n".join(user_parts)

    def _filter_memory_for_ablation(self) -> Optional[List[dict]]:
        """Filter conversation history based on memory ablation variant.

        Returns the appropriate extra_messages for the VLM call:
          - None (no_memory): No history at all
          - memory_images_only: Only images, text stripped
          - memory_text_only: Only text, images stripped
          - memory_actions_only: Only assistant turns (tool-call JSON)
          - full / other ablations: Full conversation
        """
        if not self.conversation:
            return None

        if self.ablation == "no_memory":
            return None

        if self.ablation == "memory_images_only":
            # Keep images from user turns; replace text with minimal placeholder
            filtered = []
            for msg in self.conversation:
                if msg["role"] == "user" and msg.get("images"):
                    filtered.append({
                        "role": "user",
                        "text": "(previous observation)",
                        "images": msg["images"],
                    })
            return filtered if filtered else None

        if self.ablation == "memory_text_only":
            # Keep all text but strip images
            filtered = []
            for msg in self.conversation:
                filtered.append({
                    "role": msg["role"],
                    "text": msg["text"],
                    "images": [],
                })
            return filtered if filtered else None

        if self.ablation == "memory_actions_only":
            # Only assistant turns (VLM's own tool-call decisions)
            filtered = []
            for msg in self.conversation:
                if msg["role"] == "assistant":
                    filtered.append({
                        "role": "assistant",
                        "text": msg["text"],
                        "images": [],
                    })
            return filtered if filtered else None

        # Default: full conversation (for None, no_push, no_feedback, graspnet, gpt5)
        return self.conversation

    def call_vlm_for_action(self, rgb: np.ndarray, user_prompt: str) -> dict:
        """Call the VLM and get a parsed tool-call response."""
        vlm_response = call_vlm(
            images=[rgb],
            user_prompt=user_prompt,
            system_prompt=self.system_prompt,
            model_name=self.model_name,
            temperature=0.0,
            max_tokens=16384,
            extra_messages=self._filter_memory_for_ablation(),
        )

        # Update conversation
        self.conversation.append({
            "role": "user",
            "text": user_prompt,
            "images": [rgb],
        })
        self.conversation.append({
            "role": "assistant",
            "text": json.dumps(vlm_response, ensure_ascii=False),
            "images": [],
        })

        return vlm_response

    def step(self, rgb: np.ndarray, obs: dict, demo) -> dict:
        """
        Run one step of the CLARO agent.

        Args:
            rgb: Current RGB image (H, W, 3) uint8
            obs: Observation dict from environment (includes 'seg' etc.)
            demo: RobotEnvUI instance for executing actions

        Returns:
            dict with keys:
                tool: str — which tool was called
                success: bool — whether it succeeded
                done: bool — whether episode should terminate
                reason: str — termination reason if done
                action_record: dict — full action details
        """
        if self.is_terminated:
            return {
                "tool": None,
                "success": False,
                "done": True,
                "reason": self.termination_reason,
                "action_record": None,
            }

        # Build prompt
        user_prompt = self.build_user_prompt(rgb)

        # Save debug info
        if self.log_dir:
            step_prompt_path = os.path.join(
                self.log_dir, f"step_{self.total_steps}_prompt.txt")
            with open(step_prompt_path, "w", encoding="utf-8") as f:
                f.write(user_prompt)
            img_path = os.path.join(
                self.log_dir, f"step_{self.total_steps}_img1.png")
            cv2.imwrite(img_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        if self.verbose:
            print(f"\n── Step {self.total_steps} │ Actions: "
                  f"{self.actions_taken}/{self.max_actions} │ "
                  f"Last: {self.last_tool or 'none'} ──")

        # Call VLM
        vlm_response = self.call_vlm_for_action(rgb, user_prompt)

        tool = vlm_response.get("tool", "error")
        belief = vlm_response.get("belief", "")

        if self.verbose:
            if tool == "error":
                raw = vlm_response.get("raw_response", "(empty)")
                print(f"  VLM → PARSE ERROR: {raw[:300]}")
            else:
                print(f"  VLM → {tool}: {belief}")

        # Save response
        if self.log_dir:
            resp_path = os.path.join(
                self.log_dir, f"step_{self.total_steps}_response.json")
            with open(resp_path, "w", encoding="utf-8") as f:
                json.dump(vlm_response, f, indent=2)

        # Dispatch tool
        result = self._dispatch_tool(tool, vlm_response, rgb, obs, demo)
        return result

    def _dispatch_tool(self, tool: str, vlm_response: dict,
                       rgb: np.ndarray, obs: dict, demo) -> dict:
        """Dispatch to the appropriate tool handler."""
        belief = vlm_response.get("belief", "")

        if tool in PERCEPTION_TOOLS:
            return self._handle_perception(tool, vlm_response, rgb)
        elif tool == "grasp":
            return self._handle_grasp(vlm_response, rgb, obs, demo)
        elif tool == "push":
            if self.ablation == "no_push":
                # Ablation: push tool disabled — treat as error
                self.action_history.append({
                    "step_number": self.total_steps,
                    "tool": "push",
                    "success": False,
                    "note": "Push tool disabled (ablation: no_push).",
                })
                self.last_tool = "error"
                return {"tool": "error", "success": False, "done": False,
                        "reason": None, "action_record": self.action_history[-1]}
            return self._handle_push(vlm_response, rgb, obs, demo)
        elif tool == "error":
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "error",
                "note": "VLM response could not be parsed as JSON.",
            })
            self.last_tool = "error"
            return {"tool": "error", "success": False, "done": False,
                    "reason": None, "action_record": self.action_history[-1]}
        else:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": tool,
                "belief": belief,
                "success": False,
                "note": f"Unknown tool '{tool}'.",
            })
            self.last_tool = tool
            return {"tool": tool, "success": False, "done": False,
                    "reason": None, "action_record": self.action_history[-1]}

    def _handle_perception(self, tool: str, vlm_response: dict,
                           rgb: np.ndarray) -> dict:
        """Handle survey_scene or locate_object."""
        self.perception_calls_without_action += 1
        belief = vlm_response.get("belief", "")

        if tool == "survey_scene":
            if self.verbose:
                print("  Running scene-graph perception...")
            scene_graph, labelled_img, mm, dets = perceive_scene_v2(
                rgb=rgb,
                vlm_model_name=self.model_name,
                sam_model=None,
                verbose=self.verbose,
            )
            n_objects = len(scene_graph.get("objects", []))
            if n_objects:
                self.current_scene_graph = scene_graph
                self.scene_graph_fresh = True
                if self.verbose:
                    print(f"  ✓ Scene graph: {n_objects} objects")
                # Save debug
                if self.log_dir:
                    try:
                        import yaml as _yaml
                        sg_path = os.path.join(
                            self.log_dir,
                            f"step_{self.total_steps}_scene_graph.yaml")
                        with open(sg_path, "w", encoding="utf-8") as f:
                            _yaml.safe_dump(scene_graph, f,
                                            default_flow_style=False,
                                            allow_unicode=True,
                                            sort_keys=False)
                    except Exception:
                        pass
                    try:
                        overlay = draw_scene_graph_overlay(rgb, scene_graph)
                        ov_path = os.path.join(
                            self.log_dir,
                            f"step_{self.total_steps}_img2.png")
                        cv2.imwrite(ov_path,
                                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                    except Exception:
                        pass
            else:
                if self.verbose:
                    print("  ✗ Scene graph empty")

            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "survey_scene",
                "belief": belief,
                "success": bool(n_objects),
                "n_objects_detected": n_objects,
            })

        elif tool == "locate_object":
            requested_name = vlm_response.get("object_name", "").strip()
            if not requested_name:
                self.action_history.append({
                    "step_number": self.total_steps,
                    "tool": "locate_object",
                    "object_name": "",
                    "belief": belief,
                    "success": False,
                    "note": "No object_name provided.",
                })
                self.last_tool = tool
                return {"tool": tool, "success": False, "done": False,
                        "reason": None,
                        "action_record": self.action_history[-1]}

            if self.verbose:
                print(f"  Grounding: '{requested_name}'")
            labelled_img, marker_map, detections, find_status = \
                perceive_find_object(
                    rgb=rgb,
                    target_name=requested_name,
                    molmo_processor=self.molmo_processor,
                    molmo_model=self.molmo_model,
                    sam_model=self.sam_model,
                    verbose=self.verbose,
                    target_display_name=requested_name,
                )
            n_instances = len(detections) if detections else 0

            if find_status == "found" and detections:
                self.current_labelled_img = labelled_img
                self.current_marker_map = marker_map
                self.current_detections = detections
                self.has_grounding = True
                self.latest_perception_meta = build_perception_meta(
                    "find_object", marker_map, detections,
                    rgb.shape[:2],
                    query=requested_name, status=find_status)
                if self.verbose:
                    print(f"  ✓ Grounded {n_instances} instance(s)")
            else:
                self.has_grounding = False
                self.current_labelled_img = None
                self.current_marker_map = {}
                self.current_detections = []
                self.latest_perception_meta = build_perception_meta(
                    "find_object", {}, [], rgb.shape[:2],
                    query=requested_name, status="not_found")
                if self.verbose:
                    print(f"  ✗ '{requested_name}' not found")

            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "locate_object",
                "object_name": requested_name,
                "belief": belief,
                "success": find_status == "found",
                "n_instances": n_instances,
            })

            # Save debug
            if self.log_dir and self.current_detections:
                pt_img = draw_pointing_debug(
                    rgb, self.current_detections, self.current_marker_map)
                pt_path = os.path.join(
                    self.log_dir, f"step_{self.total_steps}_point.png")
                cv2.imwrite(pt_path, cv2.cvtColor(pt_img, cv2.COLOR_RGB2BGR))
            if self.log_dir and self.current_labelled_img is not None:
                seg_path = os.path.join(
                    self.log_dir, f"step_{self.total_steps}_seg.png")
                cv2.imwrite(seg_path,
                            cv2.cvtColor(self.current_labelled_img,
                                         cv2.COLOR_RGB2BGR))

        self.last_tool = tool
        return {"tool": tool,
                "success": self.action_history[-1].get("success", False),
                "done": False, "reason": None,
                "action_record": self.action_history[-1]}

    def _handle_grasp(self, vlm_response: dict, rgb: np.ndarray,
                      obs: dict, demo) -> dict:
        """Handle grasp tool call."""
        belief = vlm_response.get("belief", "")

        if self.actions_taken >= self.max_actions:
            self.budget_rejections += 1
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "grasp",
                "belief": belief,
                "success": False,
                "note": "Budget exhausted.",
            })
            self.last_tool = "grasp"
            done = self.budget_rejections >= MAX_BUDGET_REJECTIONS
            return {"tool": "grasp", "success": False,
                    "done": done,
                    "reason": "Budget exhausted, VLM kept requesting actions." if done else None,
                    "action_record": self.action_history[-1]}

        if not self.has_grounding:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "grasp",
                "belief": belief,
                "success": False,
                "note": "No grounding. Call locate_object first.",
            })
            self.last_tool = "grasp"
            return {"tool": "grasp", "success": False,
                    "done": False, "reason": None,
                    "action_record": self.action_history[-1]}

        marker_id = vlm_response.get("object_id", None)
        if marker_id is None:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "grasp",
                "belief": belief,
                "success": False,
                "note": "No object_id provided.",
            })
            self.last_tool = "grasp"
            return {"tool": "grasp", "success": False,
                    "done": False, "reason": None,
                    "action_record": self.action_history[-1]}

        marker_id = int(marker_id)
        obj_name_from_marker = self.current_marker_map.get(marker_id, None)
        if obj_name_from_marker is None:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "grasp",
                "object_id": marker_id,
                "belief": belief,
                "success": False,
                "note": f"Marker ID {marker_id} not in current perception.",
            })
            self.last_tool = "grasp"
            return {"tool": "grasp", "success": False,
                    "done": False, "reason": None,
                    "action_record": self.action_history[-1]}

        # Find detection for this marker
        det_for_marker = None
        for det_i, det in enumerate(self.current_detections):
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
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "grasp",
                "object_id": marker_id,
                "object_name": obj_name_from_marker,
                "belief": belief,
                "success": False,
                "note": "Could not match to env object.",
            })
            self.last_tool = "grasp"
            return {"tool": "grasp", "success": False,
                    "done": False, "reason": None,
                    "action_record": self.action_history[-1]}

        # ── Grounding accuracy log ──
        _is_target_intended = any(
            w in belief.lower()
            for w in self.target_name.lower().split() if len(w) > 3
        ) if belief else False
        _grounding_match = (actual_obj_id == self._target_obj_id) if hasattr(self, '_target_obj_id') else None
        if _grounding_match:
            self.grounding_hit = True
        print(f"  [GROUNDING] obj_id={actual_obj_id}, target_obj_id="
              f"{getattr(self, '_target_obj_id', '?')}, "
              f"match={_grounding_match}, "
              f"target_intended={_is_target_intended}, "
              f"name='{actual_obj_name}'")

        if self.verbose:
            print(f"  Grasping '{actual_obj_name}'...")

        # Execute grasp
        sam_mask = det_for_marker.get("mask") if det_for_marker else None
        grasp_success = False
        grasp_result = {}

        if sam_mask is not None and self.ablation == "graspnet" and self.graspnet_model is not None:
            # Ablation: use GraspNet 6-DOF (same as ThinkGrasp/UnoGrasp pipeline)
            grasp_result = self._execute_grasp_graspnet(
                demo, sam_mask, actual_obj_id)
            grasp_success = grasp_result.get("success", False)
        elif sam_mask is not None and self.graspgen_sampler is not None:
            demo.env.set_recording_motion(True)
            grasp_result = execute_grasp_and_remove(
                demo=demo,
                obj_id=actual_obj_id,
                sam_mask=sam_mask,
                sam_model=self.sam_model,
                graspgen_sampler=self.graspgen_sampler,
                verbose=self.verbose,
            )
            grasp_success = grasp_result["success"]
            demo.env.set_recording_motion(False)

        self.actions_taken += 1
        self.grasp_attempts += 1

        # Extract executed grasp pose from attempt_details
        grasp_pose_info = None
        for att in grasp_result.get("attempt_details", []):
            if att.get("exec_result") in ("placed", "grasped_dropped", "no_contact"):
                grasp_pose_info = {
                    "grasp_pos": att.get("grasp_pos"),
                    "grasp_quat_ee": att.get("grasp_quat_ee"),
                    "grasp_angle": att.get("grasp_angle"),
                    "grasp_conf": att.get("grasp_conf"),
                }
                break

        self.action_history.append({
            "step_number": self.total_steps,
            "tool": "grasp",
            "object_id": marker_id,
            "object_name": actual_obj_name,
            "actual_obj_id": actual_obj_id,
            "belief": belief,
            "success": grasp_success,
            "grasp_pose": grasp_pose_info,
        })

        if grasp_success:
            self.grasp_successes += 1
            self.objects_removed.append((actual_obj_name, self.total_steps))
            self.failed_grasp_objects.discard(actual_obj_name)
            if self.verbose:
                print(f"  ✓ Grasped! ({self.grasp_successes}/{self.grasp_attempts})")
        else:
            self.failed_grasp_objects.add(actual_obj_name)
            if self.verbose:
                print(f"  ✗ Failed ({self.grasp_successes}/{self.grasp_attempts})")

        # Invalidate grounding after manipulation
        self._invalidate_grounding()
        self.last_tool = "grasp"

        return {"tool": "grasp", "success": grasp_success,
                "done": False, "reason": None,
                "action_record": self.action_history[-1],
                "needs_reset": True}

    def _handle_push(self, vlm_response: dict, rgb: np.ndarray,
                     obs: dict, demo) -> dict:
        """Handle push tool call."""
        belief = vlm_response.get("belief", "")

        if self.actions_taken >= self.max_actions:
            self.budget_rejections += 1
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "belief": belief,
                "success": False,
                "note": "Budget exhausted.",
            })
            self.last_tool = "push"
            done = self.budget_rejections >= MAX_BUDGET_REJECTIONS
            return {"tool": "push", "success": False,
                    "done": done,
                    "reason": "Budget exhausted, VLM kept requesting actions." if done else None,
                    "action_record": self.action_history[-1]}

        if not self.has_grounding:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "belief": belief,
                "success": False,
                "note": "No grounding. Call locate_object first.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        push_marker_id = vlm_response.get("object_id", None)
        push_direction = vlm_response.get("direction", "").strip().lower()
        push_distance_cm = vlm_response.get("distance_cm", None)

        if push_marker_id is None:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "belief": belief,
                "success": False,
                "note": "No object_id provided.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        if push_direction not in ("left", "right", "up", "down"):
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "object_id": push_marker_id,
                "belief": belief,
                "success": False,
                "note": f"Invalid direction '{push_direction}'.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        push_marker_id = int(push_marker_id)
        push_obj_name = self.current_marker_map.get(push_marker_id, None)
        if push_obj_name is None:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "object_id": push_marker_id,
                "belief": belief,
                "success": False,
                "note": f"Marker ID {push_marker_id} not found.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        # Find detection
        push_det = None
        for det_i, det in enumerate(self.current_detections):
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
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "object_id": push_marker_id,
                "object_name": push_obj_name,
                "belief": belief,
                "success": False,
                "note": "Could not match to env object.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        if self.verbose:
            print(f"  Pushing '{push_actual_name}' {push_direction}...")

        push_target_mask = push_det.get("mask") if push_det else None
        if push_target_mask is None:
            self.action_history.append({
                "step_number": self.total_steps,
                "tool": "push",
                "object_id": push_marker_id,
                "object_name": push_actual_name,
                "direction": push_direction,
                "belief": belief,
                "success": False,
                "note": "No SAM mask available.",
            })
            self.last_tool = "push"
            return {"tool": "push", "success": False, "done": False,
                    "reason": None,
                    "action_record": self.action_history[-1]}

        push_occupancy = build_sam_occupancy(
            self.current_detections, push_target_mask.shape[:2])

        demo.env.set_recording_motion(True)
        push_result = execute_push(
            demo=demo,
            obj_id=push_obj_id,
            direction=push_direction,
            target_mask=push_target_mask,
            occupancy_mask=push_occupancy,
            distance_cm=push_distance_cm,
            verbose=self.verbose,
        )
        demo.env.set_recording_motion(False)

        # Push also uses the action budget
        self.actions_taken += 1
        self.push_attempts += 1
        push_success = push_result["success"]
        if push_success:
            self.push_successes += 1

        # Extract push pose from attempt_details
        push_pose_info = None
        for att in push_result.get("attempt_details", []):
            if att.get("exec_result") == "executed":
                push_pose_info = {
                    "descent_point": att.get("descent_point"),
                    "z_push": att.get("z_push"),
                    "centroid_world": att.get("centroid_world"),
                }
                break

        self.action_history.append({
            "step_number": self.total_steps,
            "tool": "push",
            "object_id": push_marker_id,
            "object_name": push_actual_name,
            "direction": push_direction,
            "distance_cm": push_result.get("distance_cm"),
            "belief": belief,
            "success": push_success,
            "push_pose": push_pose_info,
        })

        if self.verbose:
            if push_success:
                print(f"  ✓ Pushed (actions used: {self.actions_taken}/{self.max_actions})")
            else:
                print(f"  ✗ Push failed (actions used: {self.actions_taken}/{self.max_actions})")

        # Invalidate grounding after manipulation
        self._invalidate_grounding()
        self.last_tool = "push"

        return {"tool": "push", "success": push_success,
                "done": False, "reason": None,
                "action_record": self.action_history[-1],
                "needs_reset": True}

    def _execute_grasp_graspnet(self, demo, sam_mask, obj_id):
        """Execute grasp using GraspNet 6-DOF (ablation: graspnet).
        
        Uses the same pipeline as ThinkGrasp:
        SAM mask → robot-frame point cloud → GraspNet → put_grasps_in_tray_6dof
        """
        import torch
        import open3d as o3d
        env = demo.env

        # Get robot-frame point cloud (same as ThinkGrasp's obs['points'])
        obs = env.get_obs(pointcloud=True)
        rgb_img = obs['image']
        cam_h, cam_w = rgb_img.shape[:2]
        points_3d = np.asarray(obs['points'], dtype=np.float64).reshape(cam_h, cam_w, 3)
        colors = np.asarray(rgb_img, dtype=np.float64) / 255.0

        # Resize mask to match camera if needed
        H, W = sam_mask.shape[:2]
        if (H, W) != (cam_h, cam_w):
            import cv2
            mask_bool = cv2.resize(sam_mask.astype(np.uint8), (cam_w, cam_h),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            mask_bool = sam_mask.astype(bool) if sam_mask.dtype != bool else sam_mask

        # Crop point cloud to mask (matching ThinkGrasp's crop_pointcloud style)
        crop_points = points_3d[mask_bool]
        crop_colors = colors[mask_bool]
        crop_valid = np.isfinite(crop_points).all(axis=1)
        crop_points = crop_points[crop_valid]
        crop_colors = crop_colors[crop_valid]

        if len(crop_points) < 50:
            if self.verbose:
                print(f"  [GraspNet] Too few points ({len(crop_points)})")
            return {"success": False, "attempt_details": []}

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(
            np.ascontiguousarray(crop_points, dtype=np.float64))
        pcd.colors = o3d.utility.Vector3dVector(
            np.ascontiguousarray(crop_colors, dtype=np.float64))

        if self.verbose:
            print(f"  [GraspNet] Computing grasps on {len(crop_points)} points...")

        # Match ThinkGrasp: use torch.no_grad() for inference
        with torch.no_grad():
            grasp_pose_set, _, _ = self.graspnet_model.grasp_detection(pcd, None)

        if not grasp_pose_set:
            if self.verbose:
                print("  [GraspNet] No grasps found.")
            return {"success": False, "attempt_details": []}

        # Use n_grasp_attempts (default 2) candidates — matches benchmark.yaml
        _n_attempts = 2
        poses_robot = grasp_pose_set[:_n_attempts]

        if self.verbose:
            print(f"  [GraspNet] {len(grasp_pose_set)} grasps, using top {len(poses_robot)}")
            print(f"  [Grasp] Executing {len(poses_robot)} candidates...")

        demo.env.set_recording_motion(True)
        success_grasp, success_target = demo.env.put_grasps_in_tray_6dof(
            poses=poses_robot, debug=False, vis=False
        )
        demo.env.set_recording_motion(False)

        return {"success": bool(success_grasp), "attempt_details": []}

    def _invalidate_grounding(self):
        """Invalidate perception state after a manipulation action."""
        self.has_grounding = False
        self.current_marker_map = {}
        self.current_labelled_img = None
        self.current_detections = []
        self.perception_calls_without_action = 0
        self.scene_graph_fresh = False

    def get_result(self) -> dict:
        """Get the final result summary for this episode."""
        return {
            "total_vlm_steps": self.total_steps,
            "manipulation_actions": self.actions_taken,
            "grasp_attempts": self.grasp_attempts,
            "grasp_successes": self.grasp_successes,
            "push_attempts": self.push_attempts,
            "push_successes": self.push_successes,
            "objects_removed": [name for name, _ in self.objects_removed],
            "action_history": self.action_history,
            "grounding_hit": self.grounding_hit,
        }


# ---------------------------------------------------------------------------
# Convenience function for running a full CLARO episode
# ---------------------------------------------------------------------------

def run_claro_episode(
    demo,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    molmo_processor,
    molmo_model,
    sam_model,
    graspgen_sampler=None,
    graspnet_model=None,
    max_actions: int = MAX_ACTIONS_PER_SCENE,
    model_name: str = "gcp/google/gemini-3.1-pro-preview",
    verbose: bool = True,
    log_file=None,
    initial_seg=None,
    check_success_fn=None,
    ablation: str = None,
    task_instruction: str = None,
) -> dict:
    """
    Run a full CLARO episode (convenience wrapper around ClaroAgent).

    This is the high-level function that the demo.py environment
    interface calls. It handles the full loop:
    1. Create agent
    2. Loop: get image → agent decides → execute → check success
    3. Return results

    Args:
        demo: RobotEnvUI instance
        target_name: Name of target object to grasp
        target_obj_id: PyBullet body ID of target
        base_path: Base path for saving episode files
        check_success_fn: Function(env, target_obj_id) -> bool
            Checks if target is in basket. If None, uses default.
        ... (other args as before)

    Returns:
        Result dict with success/failure info and metrics.
    """
    from claro.perception import build_sam_occupancy  # ensure available

    ep_dir = os.path.dirname(base_path)
    viz_dir = os.path.join(ep_dir, "vlm_steps")
    os.makedirs(viz_dir, exist_ok=True)

    # Create agent
    agent = ClaroAgent(
        model_name=model_name,
        target_name=target_name,
        max_actions=max_actions,
        molmo_processor=molmo_processor,
        molmo_model=molmo_model,
        sam_model=sam_model,
        graspgen_sampler=graspgen_sampler,
        graspnet_model=graspnet_model,
        verbose=verbose,
        log_dir=viz_dir,
        ablation=ablation,
        task_instruction=task_instruction,
    )
    agent._target_obj_id = target_obj_id  # for grounding accuracy logging

    # Save system prompt
    with open(os.path.join(viz_dir, "system_prompt.txt"), "w",
              encoding="utf-8") as f:
        f.write(agent.system_prompt)

    # Create cam_capture directory for per-step RGB-D and state logging
    cam_capture_dir = os.path.join(ep_dir, "cam_capture")
    os.makedirs(cam_capture_dir, exist_ok=True)

    # Start video recording
    vid_path = f"{base_path}_video.mp4"
    demo.env.camera.start_recording(vid_path)

    status = "fail"
    fail_reason = None
    task_success = False

    def _log(msg: str):
        if log_file is not None:
            log_file.write(msg + "\n")
            log_file.flush()

    def _save_cam_capture(step: int, rgb_img, depth_img, action_record, env):
        """Save RGB-D, sim state, and action info for this step."""
        import pybullet as p

        step_prefix = os.path.join(cam_capture_dir, f"step_{step:03d}")

        # Save RGB
        cv2.imwrite(f"{step_prefix}_rgb.png",
                    cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR))

        # Save depth as 16-bit PNG (millimeters) for lossless storage
        depth_mm = (depth_img * 1000).astype(np.uint16)
        cv2.imwrite(f"{step_prefix}_depth.png", depth_mm)

        # Build sim state: 3D pose of every object
        sim_state = {
            "step": step,
            "objects": [],
        }
        for oid, oname in zip(env.obj_ids, env.obj_names):
            try:
                pos, orn = p.getBasePositionAndOrientation(oid)
                sim_state["objects"].append({
                    "obj_id": int(oid),
                    "name": oname,
                    "position": list(pos),
                    "orientation_quat": list(orn),  # [x, y, z, w]
                })
            except Exception:
                pass

        # Add action info if this step had a manipulation
        if action_record is not None:
            tool = action_record.get("tool")
            action_info = {
                "tool": tool,
                "success": action_record.get("success"),
                "object_name": action_record.get("object_name"),
                "belief": action_record.get("belief"),
            }
            if tool == "grasp":
                action_info["object_id_marker"] = action_record.get("object_id")
                action_info["object_id_pybullet"] = action_record.get("actual_obj_id")
                grasp_pose = action_record.get("grasp_pose")
                if grasp_pose:
                    action_info["grasp_pos_xyz"] = grasp_pose.get("grasp_pos")
                    action_info["grasp_quat_ee"] = grasp_pose.get("grasp_quat_ee")
                    action_info["grasp_angle_deg"] = grasp_pose.get("grasp_angle")
                    action_info["grasp_confidence"] = grasp_pose.get("grasp_conf")
            elif tool == "push":
                action_info["direction"] = action_record.get("direction")
                action_info["distance_cm"] = action_record.get("distance_cm")
                action_info["object_id_marker"] = action_record.get("object_id")
                push_pose = action_record.get("push_pose")
                if push_pose:
                    action_info["descent_point_xyz"] = push_pose.get("descent_point")
                    action_info["push_z"] = push_pose.get("z_push")
                    action_info["target_centroid_xyz"] = push_pose.get("centroid_world")
            sim_state["action"] = action_info
        else:
            sim_state["action"] = None

        # Write sim state JSON
        with open(f"{step_prefix}_state.json", "w", encoding="utf-8") as f:
            json.dump(sim_state, f, indent=2, cls=_NumpyEncoder)

    try:
        demo.env.reset_robot()
        obs = demo.update()

        # Recapture seg after reset
        if initial_seg is not None:
            _, _, initial_seg = demo.env.camera.get_cam_img_pybullet()

        max_total_steps = max_actions * 5 + 10  # generous: perception calls are free

        while agent.total_steps < max_total_steps:
            # Check success BEFORE acting (after any grasp or push)
            if agent.actions_taken > 0 or agent.push_attempts > 0:
                if check_success_fn:
                    task_success = check_success_fn(demo.env, target_obj_id)
                else:
                    task_success = _default_check_success(demo.env, target_obj_id)
                if task_success:
                    status = "success"
                    if verbose:
                        print(f"  ✓✓ TARGET IN BASKET! Task completed.")
                    break

            # Capture image (RGB + depth from PyBullet)
            rgb, _depth, _seg_fresh = demo.env.camera.get_cam_img()
            # Also get PyBullet depth (linearized) for saving
            _, pb_depth, pb_seg = demo.env.camera.get_cam_img_pybullet()
            if initial_seg is not None and agent.actions_taken == 0:
                seg_pb = initial_seg
            else:
                seg_pb = _seg_fresh

            obs_dict = {"seg": seg_pb}

            # Agent step
            result = agent.step(rgb, obs_dict, demo)

            # Save cam_capture for this step
            action_record = result.get("action_record")
            _save_cam_capture(agent.total_steps, rgb, pb_depth,
                              action_record, demo.env)

            if result.get("done"):
                fail_reason = result.get("reason")
                break

            # After manipulation, reset robot and update obs
            if result.get("needs_reset"):
                demo.env.reset_robot()
                obs = demo.update()
                initial_seg = None

        else:
            fail_reason = f"Maximum steps exceeded ({agent.total_steps})."

        # Final success check
        if not task_success:
            if check_success_fn:
                task_success = check_success_fn(demo.env, target_obj_id)
            else:
                task_success = _default_check_success(demo.env, target_obj_id)
            if task_success:
                status = "success"

    finally:
        demo.env.camera.stop_recording()
        # Re-encode video
        _reencode_video(vid_path)

        # Save .blend file
        blend_path = f"{base_path}_scene.blend"
        try:
            renderer = getattr(demo.env.camera, '_blender_renderer', None)
            if renderer is not None:
                motion_log = demo.env.get_motion_log()
                if motion_log:
                    renderer.load_robot_into_scene(demo.env.physicsClient)
                    renderer.insert_keyframes(motion_log, fps=30)
                renderer.save_blend(blend_path)
                if verbose:
                    n_frames = len(motion_log) if motion_log else 0
                    print(f"  Saved .blend: {blend_path} ({n_frames} keyframes)")
                demo.env.clear_motion_log()
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not save .blend: {e}")

    if status != "success":
        if fail_reason is None:
            fail_reason = "Episode ended without grasping the target."
        if verbose:
            print(f"\n  ── FAILED: {fail_reason}")

    # Build final result
    agent_result = agent.get_result()
    agent_result.update({
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "target_obj_id": int(target_obj_id),
        "fail_reason": fail_reason,
    })
    return agent_result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_check_success(env, target_obj_id: int) -> bool:
    """Check if target object is in the basket/tray."""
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


def _reencode_video(input_path: str, output_fps: int = 10):
    """Re-encode video with ffmpeg for compatibility."""
    import subprocess
    if not os.path.exists(input_path):
        return
    tmp_path = input_path + ".tmp.mp4"
    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", input_path,
            "-c:v", "libx264", "-preset", "fast",
            "-crf", "23", "-r", str(output_fps),
            "-pix_fmt", "yuv420p",
            tmp_path,
        ], capture_output=True, timeout=60)
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, input_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
