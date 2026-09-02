"""
graspmas/agent.py
"""

import os
import asyncio
import subprocess
from typing import Any, Dict, Optional
import sys
import contextlib

import cv2
import numpy as np

from graspmas.graspmas import GraspMAS


MAX_ACTIONS_PER_SCENE = 10

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()

def normalize_roll_pi(roll: float) -> float:
    """Normalize parallel-jaw roll to [-pi/2, pi/2)."""
    return float(((roll + np.pi / 2) % np.pi) - np.pi / 2)


def pixel_to_robot_xyz(
    env,
    u: float,
    v: float,
    search_radii=(0, 2, 4, 8, 16),
) -> np.ndarray:
    """Convert image pixel (u, v) to robot-frame xyz."""
    pc_cam = env.camera.get_pointcloud()
    H, W = pc_cam.shape[:2]

    u = int(np.clip(round(u), 0, W - 1))
    v = int(np.clip(round(v), 0, H - 1))

    p_cam = None

    for r in search_radii:
        x0, x1 = max(0, u - r), min(W, u + r + 1)
        y0, y1 = max(0, v - r), min(H, v + r + 1)

        pts = pc_cam[y0:y1, x0:x1].reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]

        if len(pts) > 0:
            p_cam = np.median(pts, axis=0)
            break

    if p_cam is None:
        raise RuntimeError(f"No valid pointcloud point near pixel ({u}, {v})")

    p = p_cam.copy()
    p[1] = -p[1]
    p[2] = -p[2]

    p_h = np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    p_robot = (env.cam_to_robot_base @ p_h)[:3]

    return p_robot

def convert_grasp_pose_to_action(
    env,
    grasp_pose,
    table_z: Optional[float] = None,
):
    """
    Convert one GraspMAS 2D grasp pose to one 4DoF action.

    Input:
        [quality, x, y, w, h, angle]

    Output:
        (x, y, z, roll, gripper_opening_length, obj_height)

    Roll convention:
        roll = -theta_robot + pi/2
    """
    arr = np.asarray(grasp_pose, dtype=np.float64).reshape(-1)

    if arr.size < 6:
        raise ValueError(f"Expected [quality, x, y, w, h, angle], got {grasp_pose}")

    x_img = float(arr[1])
    y_img = float(arr[2])
    w_px = float(arr[3])
    angle = float(arr[5])

    if abs(angle) > 2 * np.pi:
        angle = np.deg2rad(angle)

    if table_z is None:
        table_z = float(getattr(env, "Z_TABLE_TOP", 0.785))

    center_xyz = pixel_to_robot_xyz(env, x_img, y_img)

    axis_px = w_px
    du = 0.5 * axis_px * np.cos(angle)
    dv = 0.5 * axis_px * np.sin(angle)

    p1_robot = pixel_to_robot_xyz(env, x_img - du, y_img - dv)
    p2_robot = pixel_to_robot_xyz(env, x_img + du, y_img + dv)

    d_robot = p2_robot[:2] - p1_robot[:2]
    theta_robot = float(np.arctan2(d_robot[1], d_robot[0]))

    roll = normalize_roll_pi(-theta_robot + np.pi / 2)

    gripper_opening_length = float(np.linalg.norm(d_robot))
    obj_height = float(max(center_xyz[2] - table_z, 0.0))

    return (
        float(center_xyz[0]),
        float(center_xyz[1]),
        float(center_xyz[2]),
        float(roll),
        float(gripper_opening_length),
        float(obj_height),
    )


class GraspMASAgent:
    """
    GraspMAS baseline agent.

    One step:
        RGB image -> GraspMAS query -> 2D grasp pose
        -> 4DoF action -> execute.
    """

    def __init__(
        self,
        target_name: str,
        api_file: str = "api.key",
        max_round: int = 5,
        max_actions: int = MAX_ACTIONS_PER_SCENE,
        verbose: bool = True,
        log_dir: Optional[str] = None,
    ):
        self.target_name = target_name
        self.api_file = api_file
        self.max_round = int(max_round)
        self.max_actions = int(max_actions)
        self.verbose = verbose
        self.log_dir = log_dir

        self.total_steps = 0
        self.total_vlm_steps = 0
        self.actions_taken = 0
        self.grasp_attempts = 0
        self.grasp_successes = 0
        self.grounding_hit = False
        self.action_history = []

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
        return self.is_budget_exhausted

    @property
    def termination_reason(self) -> Optional[str]:
        if self.is_budget_exhausted:
            return "Manipulation budget exhausted without grasping target."
        return None

    def build_user_prompt(self) -> str:
        return (
            f'Grasp the "{self.target_name.replace("_", " ")}" '
            f'in this cluttered tabletop image. '
            f'The target object may be partially or fully occluded by other objects. '
            f'Return valid grasp poses for the target object.'
        )

    def call_graspmas(self, rgb: np.ndarray, depth: np.ndarray = None):
        if self.log_dir is None:
            raise ValueError("log_dir must be set.")

        graspmas = GraspMAS(
            api_file=self.api_file,
            max_round=self.max_round,
        )

        response_path = os.path.join(
            self.log_dir,
            f"step_{self.total_steps:03d}_response.txt",
        )

        with open(response_path, "w", encoding="utf-8") as response_file:
            tee_stdout = Tee(sys.stdout, response_file)
            tee_stderr = Tee(sys.stderr, response_file)

            with contextlib.redirect_stdout(tee_stdout), \
                contextlib.redirect_stderr(tee_stderr):

                _, grasp_output = asyncio.run(
                    graspmas.query(
                        query=self.target_name.replace("_", " "),
                        image=rgb,
                        depth=depth,
                        save_folder=str(self.log_dir),
                        step_idx=self.total_steps,
                    )
                )

        rounds_used = int(getattr(graspmas, "rounds_used", self.max_round))
        return grasp_output, rounds_used

    def step(self, rgb: np.ndarray, obs: dict, demo) -> Dict[str, Any]:
        if self.is_terminated:
            return {
                "tool": None,
                "success": False,
                "done": True,
                "reason": self.termination_reason,
                "action_record": None,
            }

        self.total_steps += 1

        if self.verbose:
            print(
                f"\n── GraspMAS Step {self.total_steps} │ "
                f"Actions: {self.actions_taken}/{self.max_actions} ──"
            )

        grasp_output, rounds_used = self.call_graspmas(rgb, obs.get("depth"))
        self.total_vlm_steps += int(rounds_used)

        if not grasp_output:
            reason = f"No grasp returned after {self.max_round} GraspMAS rounds."

            action_record = {
                "step_number": self.total_steps,
                "tool": "graspmas_grasp",
                "object_name": self.target_name,
                "success": False,
                "note": reason,
            }
            self.action_history.append(action_record)

            return {
                "tool": "graspmas_grasp",
                "success": False,
                "done": True,
                "reason": reason,
                "action_record": action_record,
            }

        # GraspMAS may return either one grasp or ranked grasps.
        if isinstance(grasp_output[0], list):
            grasp_poses = grasp_output
        else:
            grasp_poses = [grasp_output]

        # ── Grounding accuracy log ──
        # Check if the first predicted grasp pixel overlaps with the target object
        _first_pose = grasp_poses[0]
        _gx_img = int(round(float(_first_pose[1])))  # x pixel
        _gy_img = int(round(float(_first_pose[2])))  # y pixel
        _seg = obs.get("seg")
        _grounding_match = None
        _grounded_obj_id = None
        if _seg is not None:
            H_seg, W_seg = _seg.shape[:2]
            if 0 <= _gy_img < H_seg and 0 <= _gx_img < W_seg:
                _grounded_obj_id = int(_seg[_gy_img, _gx_img])
                _grounding_match = (_grounded_obj_id == self._target_obj_id) if hasattr(self, '_target_obj_id') else None
                if _grounding_match:
                    self.grounding_hit = True
                print(f"  [GROUNDING] pixel=({_gx_img},{_gy_img}), "
                      f"obj_id={_grounded_obj_id}, "
                      f"target_obj_id={getattr(self, '_target_obj_id', '?')}, "
                      f"match={_grounding_match}")

        grasp_actions = [
            convert_grasp_pose_to_action(demo.env, grasp_pose)
            for grasp_pose in grasp_poses
        ]

        demo.env.set_recording_motion(True)
        try:
            success_grasp, success_target = demo.env.put_grasps_in_tray_4dof(
                grasp_actions,
                debug=False,
                vis=False,
            )
        finally:
            demo.env.set_recording_motion(False)

        self.actions_taken += 1
        self.grasp_attempts += 1

        if success_grasp:
            self.grasp_successes += 1

        action_record = {
            "step_number": self.total_steps,
            "tool": "graspmas_grasp",
            "object_name": self.target_name,
            "success": bool(success_grasp),
            "success_target": bool(success_target),
        }

        self.action_history.append(action_record)

        if self.verbose:
            print(
                f"[GraspMAS] grasp_success={success_grasp}, "
                f"target_success={success_target}"
            )

        return {
            "tool": "graspmas_grasp",
            "success": bool(success_grasp),
            "done": self.is_terminated,
            "reason": self.termination_reason,
            "action_record": action_record,
            "needs_reset": True,
        }

    def get_result(self) -> Dict[str, Any]:
        return {
            "total_vlm_steps": int(self.total_vlm_steps),
            "manipulation_actions": int(self.actions_taken),
            "grasp_attempts": int(self.grasp_attempts),
            "grasp_successes": int(self.grasp_successes),
            "push_attempts": 0,
            "push_successes": 0,
            "objects_removed": [],
            "action_history": self.action_history,
            "grounding_hit": self.grounding_hit,
        }


def run_graspmas_episode(
    demo,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    api_file: str = "api.key",
    max_round: int = 5,
    max_actions: int = MAX_ACTIONS_PER_SCENE,
    verbose: bool = True,
    log_file=None,
    check_success_fn=None,
) -> Dict[str, Any]:
    ep_dir = os.path.dirname(base_path)
    viz_dir = os.path.join(ep_dir, "vlm_steps")
    os.makedirs(viz_dir, exist_ok=True)

    agent = GraspMASAgent(
        target_name=target_name,
        api_file=api_file,
        max_round=max_round,
        max_actions=max_actions,
        verbose=verbose,
        log_dir=viz_dir,
    )
    agent._target_obj_id = target_obj_id  # for grounding accuracy logging

    vid_path = f"{base_path}_video.mp4"
    demo.env.camera.start_recording(vid_path)

    status = "fail"
    fail_reason = None
    task_success = False

    try:
        demo.env.reset_robot()
        demo.update()

        max_total_steps = max_actions * 3 + 5

        while agent.total_steps < max_total_steps:
            if agent.actions_taken > 0:
                if check_success_fn is not None:
                    task_success = check_success_fn(demo.env, target_obj_id)
                else:
                    task_success = _default_check_success(demo.env, target_obj_id)

                if task_success:
                    status = "success"
                    fail_reason = None
                    if verbose:
                        print("  ✓✓ TARGET IN BASKET! Task completed.")
                    break

            rgb, depth, seg = demo.env.camera.get_cam_img()
            obs = {"depth": depth, "seg": seg}

            result = agent.step(rgb, obs, demo)

            if result.get("done"):
                fail_reason = result.get("reason")
                break

            if result.get("needs_reset"):
                demo.env.reset_robot()
                demo.update()

        else:
            fail_reason = f"Maximum steps exceeded ({agent.total_steps})."

        if status != "success":
            if check_success_fn is not None:
                task_success = check_success_fn(demo.env, target_obj_id)
            else:
                task_success = _default_check_success(demo.env, target_obj_id)

            if task_success:
                status = "success"
                fail_reason = None

        if status != "success" and fail_reason is None:
            fail_reason = (
                agent.termination_reason
                or "Episode ended without grasping the target."
            )

    finally:
        demo.env.camera.stop_recording()
        _reencode_video(vid_path)

        blend_path = f"{base_path}_scene.blend"
        try:
            renderer = getattr(demo.env.camera, "_blender_renderer", None)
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

    if status != "success" and verbose:
        print(f"\n  ── FAILED: {fail_reason}")

    agent_result = agent.get_result()
    agent_result.update({
        "status": status,
        "task_success": bool(task_success),
        "target_name": target_name,
        "target_obj_id": int(target_obj_id),
        "fail_reason": fail_reason,
    })

    return agent_result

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
