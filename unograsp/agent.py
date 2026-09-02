"""
unograsp/agent.py — UnoGrasp episode runner for the CLARO benchmark.

Pipeline per step:
  1. Capture RGB + depth from environment
  2. Query UnoGrasp VLM: "Which object to remove first to grasp {target}?"
  3. Get 2D point(s) from model output
  4. SAM3 segment at predicted point → binary mask
  5. Mask → cropped point cloud → GraspNet 6-DOF grasps
  6. Execute grasp + place in tray (via env.put_grasps_in_tray_6dof)
  7. Check success, repeat
"""

import os
import subprocess
from typing import Any, Dict, Optional, Callable

import cv2
import numpy as np
import torch

from unograsp.model import UnoGraspModel


def run_unograsp_episode(
    demo,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    unograsp_model: UnoGraspModel,
    sam_model,
    graspnet_model,
    max_actions: int = 10,
    n_grasp_attempts: int = 2,
    verbose: bool = True,
    log_file=None,
    check_success_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Run one episode using UnoGrasp baseline."""
    ep_dir = os.path.dirname(base_path)
    viz_dir = os.path.join(ep_dir, "vlm_steps")
    os.makedirs(viz_dir, exist_ok=True)

    vid_path = f"{base_path}_video.mp4"
    demo.env.camera.start_recording(vid_path)

    status = "fail"
    fail_reason = None
    task_success = False

    total_vlm_steps = 0
    grasp_attempts = 0
    grasp_successes = 0
    grounding_hit = False
    objects_removed = []
    action_history = []

    try:
        demo.env.reset_robot()
        demo.update()

        # Budget tracks actual grasp executions (not perception failures).
        # max_vlm_steps prevents infinite loops from repeated perception fails.
        manipulation_actions = 0
        max_vlm_steps = max_actions * 3  # generous cap for perception retries
        consecutive_perception_fails = 0
        _MAX_CONSEC_PERCEPTION_FAILS = 6  # stop if perception keeps failing

        step_idx = 0
        while manipulation_actions < max_actions and step_idx < max_vlm_steps:
            # ── Check success before acting ──
            if step_idx > 0:
                task_success = _check_success(demo.env, target_obj_id, check_success_fn)
                if task_success:
                    status = "success"
                    if verbose:
                        print(f"  ✓✓ TARGET IN BASKET after {manipulation_actions} grasp actions!")
                    break

            # ── 1. Capture observation ──
            rgb, depth, seg = demo.env.camera.get_cam_img()
            H, W = rgb.shape[:2]
            total_vlm_steps += 1

            # ── 2. Query UnoGrasp ──
            if verbose:
                print(f"\n  ── Step {step_idx+1} (grasps: {manipulation_actions}/{max_actions}) ──")
                print(f"  [UnoGrasp] Querying for target: '{target_name}'")

            raw_output, points = unograsp_model.query(
                image=rgb,
                target_name=target_name,
                img_h=H,
                img_w=W,
                question_idx=step_idx,
            )

            if verbose:
                print(f"  [UnoGrasp] Raw output: {raw_output[:300]}")
                print(f"  [UnoGrasp] Predicted points: {points}")

            # Save step visualization
            _save_step_viz(rgb, points, target_name, raw_output, viz_dir, step_idx)

            if not points:
                if verbose:
                    print("  [UnoGrasp] No points predicted — cannot act.")
                action_history.append({
                    "step": step_idx, "action": "vlm_fail",
                    "reason": "no points in output",
                    "raw_output": raw_output[:500],
                })
                consecutive_perception_fails += 1
                if consecutive_perception_fails >= _MAX_CONSEC_PERCEPTION_FAILS:
                    fail_reason = f"Perception failed {_MAX_CONSEC_PERCEPTION_FAILS} times consecutively."
                    break
                step_idx += 1
                continue

            # Take the FIRST predicted point (top-most obstruction or target itself)
            px, py, obj_name = points[0]
            if verbose:
                print(f"  [UnoGrasp] Grasping '{obj_name}' at pixel ({px}, {py})")

            # ── Grounding accuracy log ──
            # seg is captured at the start of this step (line: rgb, depth, seg = ...)
            _seg = seg
            if _seg is not None:
                _py_clamp = min(max(int(py), 0), _seg.shape[0] - 1)
                _px_clamp = min(max(int(px), 0), _seg.shape[1] - 1)
                _grounded_obj_id = int(_seg[_py_clamp, _px_clamp])
                _grounding_match = (_grounded_obj_id == target_obj_id)
                if _grounding_match:
                    grounding_hit = True
                _is_target_directed = (obj_name.lower().strip() == target_name.lower().strip() or
                                       target_name.lower() in obj_name.lower())
                print(f"  [GROUNDING] pixel=({px},{py}), "
                      f"obj_id={_grounded_obj_id}, "
                      f"target_obj_id={target_obj_id}, "
                      f"match={_grounding_match}, "
                      f"target_directed={_is_target_directed}, "
                      f"predicted_name='{obj_name}'")

            # ── 3. SAM3 segment at predicted point ──
            mask = _sam_segment(sam_model, rgb, px, py, verbose=verbose, label=obj_name)
            if mask is None:
                if verbose:
                    print(f"  [SAM3] Segmentation failed at ({px}, {py})")
                action_history.append({
                    "step": step_idx, "action": "sam_fail",
                    "point": [px, py], "object": obj_name
                })
                consecutive_perception_fails += 1
                if consecutive_perception_fails >= _MAX_CONSEC_PERCEPTION_FAILS:
                    fail_reason = f"Perception failed {_MAX_CONSEC_PERCEPTION_FAILS} times consecutively."
                    break
                step_idx += 1
                continue

            # Save SAM mask visualization
            _save_mask_viz(rgb, mask, px, py, obj_name, viz_dir, step_idx)

            # ── 4. Mask → cropped point cloud in ROBOT frame (with colors for GraspNet) ──
            # get_obs transforms pointcloud to robot frame (same as ThinkGrasp pipeline)
            obs = demo.env.get_obs(pointcloud=True)
            pc_robot = obs['points'].reshape(H, W, 3)  # H×W×3 in robot base frame
            cropped_pc = _mask_to_pointcloud(pc_robot, mask, rgb=rgb)

            if cropped_pc is None or len(cropped_pc.points) < 50:
                n_pts = len(cropped_pc.points) if cropped_pc else 0
                if verbose:
                    print(f"  [PointCloud] Too few points in masked region ({n_pts})")
                action_history.append({
                    "step": step_idx, "action": "pc_fail",
                    "point": [px, py], "object": obj_name, "n_points": n_pts
                })
                consecutive_perception_fails += 1
                if consecutive_perception_fails >= _MAX_CONSEC_PERCEPTION_FAILS:
                    fail_reason = f"Perception failed {_MAX_CONSEC_PERCEPTION_FAILS} times consecutively."
                    break
                step_idx += 1
                continue

            # ── 5. GraspNet 6-DOF grasps (in robot frame, same as ThinkGrasp) ──
            if verbose:
                print(f"  [GraspNet] Computing grasps on {len(cropped_pc.points)} points...")

            # grasp_detection applies angle filtering and eelink transform,
            # returns list of 7-element poses [x, y, z, qx, qy, qz, qw] in robot frame
            grasp_pose_set, _, _ = graspnet_model.grasp_detection(cropped_pc, None)

            if not grasp_pose_set:
                if verbose:
                    print("  [GraspNet] No grasps found.")
                action_history.append({
                    "step": step_idx, "action": "grasp_gen_fail",
                    "point": [px, py], "object": obj_name
                })
                consecutive_perception_fails += 1
                if consecutive_perception_fails >= _MAX_CONSEC_PERCEPTION_FAILS:
                    fail_reason = f"Perception failed {_MAX_CONSEC_PERCEPTION_FAILS} times consecutively."
                    break
                step_idx += 1
                continue

            # ── Perception succeeded — reset consecutive fail counter ──
            consecutive_perception_fails = 0

            # Limit to n_grasp_attempts candidates
            poses_robot = grasp_pose_set[:n_grasp_attempts]

            if verbose:
                print(f"  [GraspNet] {len(grasp_pose_set)} grasps, using top {len(poses_robot)}")
                print(f"  [Grasp] Executing {len(poses_robot)} candidates...")

            grasp_attempts += len(poses_robot)
            manipulation_actions += 1
            demo.env.set_recording_motion(True)
            success_grasp, success_target = demo.env.put_grasps_in_tray_6dof(
                poses_robot, debug=False, vis=False
            )
            demo.env.set_recording_motion(False)

            if success_grasp:
                grasp_successes += 1
                objects_removed.append(obj_name)
                if verbose:
                    print(f"  ✓ Grasp + place succeeded! Removed '{obj_name}'")
            else:
                if verbose:
                    print(f"  ✗ Grasp failed for '{obj_name}'")

            action_history.append({
                "step": step_idx,
                "action": "grasp",
                "point": [px, py],
                "object": obj_name,
                "success": bool(success_grasp),
                "n_candidates": len(poses_robot),
            })

            # Reset robot after grasp attempt
            demo.env.reset_robot()
            demo.update()
            step_idx += 1

        # Final success check
        if status != "success":
            task_success = _check_success(demo.env, target_obj_id, check_success_fn)
            if task_success:
                status = "success"
                fail_reason = None
            else:
                if not fail_reason:
                    fail_reason = "Target not in basket after budget exhausted."

    except Exception as e:
        import traceback
        fail_reason = f"Exception: {e}"
        if verbose:
            traceback.print_exc()

    finally:
        demo.env.camera.stop_recording()
        _reencode_video(vid_path)

        # Save .blend animation
        blend_path = f"{base_path}_scene.blend"
        try:
            renderer = getattr(demo.env.camera, "_blender_renderer", None)
            if renderer is not None:
                renderer.load_robot_into_scene(demo.env.physicsClient)
                motion_log = demo.env.get_motion_log()
                if motion_log:
                    renderer.insert_keyframes(motion_log, fps=30)
                renderer.save_blend(blend_path)
                demo.env.clear_motion_log()
        except Exception as e:
            if verbose:
                print(f"  Warning: Could not save .blend: {e}")

    if status != "success" and verbose:
        print(f"\n  ── FAILED: {fail_reason}")

    return {
        "status": status,
        "task_success": bool(task_success),
        "target_name": target_name,
        "target_obj_id": int(target_obj_id),
        "total_vlm_steps": total_vlm_steps,
        "manipulation_actions": len([a for a in action_history if a["action"] == "grasp"]),
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": objects_removed,
        "action_history": action_history,
        "fail_reason": fail_reason,
        "grounding_hit": grounding_hit,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _check_success(env, target_obj_id, check_success_fn):
    """Check if target is in basket."""
    if check_success_fn is not None:
        return check_success_fn(env, target_obj_id)
    import pybullet as p
    try:
        pos, _ = p.getBasePositionAndOrientation(target_obj_id)
    except Exception:
        return False
    target_zone = getattr(env, "TARGET_ZONE_POS", [0.7, 0.0, 0.785])
    dx = abs(pos[0] - target_zone[0])
    dy = abs(pos[1] - target_zone[1])
    dz = pos[2] - target_zone[2]
    return dx < 0.15 and dy < 0.15 and -0.05 < dz < 0.25


def _sam_segment(sam_model, rgb, px, py, verbose=True, label=""):
    """Run SAM3 at a single point. Returns mask (H×W bool) or None.
    
    If the first attempt returns no mask, tries a small jitter grid around
    the original point to handle slight localization errors.
    """
    H, W = rgb.shape[:2]
    px = max(0, min(px, W - 1))
    py = max(0, min(py, H - 1))

    # Try the original point first, then jittered offsets
    offsets = [(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8),
               (-12, -12), (12, -12), (-12, 12), (12, 12)]
    for dx, dy in offsets:
        qx = max(0, min(px + dx, W - 1))
        qy = max(0, min(py + dy, H - 1))
        try:
            results = sam_model.predict(source=rgb, points=[[qx, qy]], labels=[1], verbose=False)
            if results and results[0].masks is not None and len(results[0].masks.data) > 0:
                mask = results[0].masks.data[0].bool().cpu().numpy()
                if (dx, dy) != (0, 0) and verbose:
                    print(f"  [SAM3] Succeeded with jitter ({dx},{dy}) → ({qx},{qy})")
                return mask
        except Exception as e:
            if verbose and (dx, dy) == (0, 0):
                print(f"  [SAM3] Error for '{label}' at ({qx}, {qy}): {e}")
    return None


def _mask_to_pointcloud(pc_cam: np.ndarray, mask: np.ndarray, rgb: np.ndarray = None):
    """Convert masked region of camera point cloud to Open3D point cloud.
    
    Args:
        pc_cam: H×W×3 point cloud in camera frame
        mask: H×W boolean mask
        rgb: H×W×3 uint8 RGB image (needed for GraspNet which requires colors)
    """
    import open3d as o3d

    H, W = mask.shape[:2]
    pc_h, pc_w = pc_cam.shape[:2]

    # Resize mask if dimensions don't match
    if (H, W) != (pc_h, pc_w):
        mask_resized = cv2.resize(mask.astype(np.uint8), (pc_w, pc_h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        mask_resized = mask

    points = pc_cam[mask_resized]

    # Get colors if available
    colors = None
    if rgb is not None:
        rgb_h, rgb_w = rgb.shape[:2]
        if (rgb_h, rgb_w) != (pc_h, pc_w):
            rgb_resized = cv2.resize(rgb, (pc_w, pc_h))
        else:
            rgb_resized = rgb
        colors = rgb_resized[mask_resized].astype(np.float64) / 255.0

    # Filter invalid/inf points
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    if colors is not None:
        colors = colors[valid]

    if len(points) < 10:
        return None

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        # Fallback: uniform gray color
        pcd.colors = o3d.utility.Vector3dVector(
            np.full((len(points), 3), 0.5, dtype=np.float64)
        )
    return pcd


def _save_step_viz(rgb, points, target_name, raw_output, viz_dir, step_idx):
    """Save visualization of predicted points on RGB image."""
    viz = rgb.copy()

    for px, py, name in points:
        color = (0, 255, 0)
        cv2.circle(viz, (px, py), 8, color, 2)
        cv2.line(viz, (px - 12, py), (px + 12, py), color, 2)
        cv2.line(viz, (px, py - 12), (px, py + 12), color, 2)
        cv2.putText(viz, name[:30], (px + 10, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(viz, f"Target: {target_name}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(viz, f"Step {step_idx}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imwrite(os.path.join(viz_dir, f"step_{step_idx:03d}_unograsp.png"),
                cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))

    with open(os.path.join(viz_dir, f"step_{step_idx:03d}_output.txt"), "w") as f:
        f.write(f"Target: {target_name}\n")
        f.write(f"Points: {points}\n\n")
        f.write(raw_output)


def _save_mask_viz(rgb, mask, px, py, obj_name, viz_dir, step_idx):
    """Save SAM mask overlay visualization."""
    viz = rgb.copy()
    overlay = np.zeros_like(viz)
    overlay[mask] = [0, 255, 0]
    viz = cv2.addWeighted(viz, 0.7, overlay, 0.3, 0)
    cv2.circle(viz, (px, py), 6, (255, 0, 0), -1)
    cv2.putText(viz, f"SAM: {obj_name}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(viz_dir, f"step_{step_idx:03d}_sam_mask.png"),
                cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))


def _reencode_video(input_path: str, output_fps: int = 10):
    """Re-encode video with ffmpeg for compatibility."""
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
