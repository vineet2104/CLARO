"""
unograsp/agent_gsam.py — UnoGrasp with GroundedSAM + GraspNet (authors' pipeline).

This implements the exact pipeline described in the UnoGrasp paper:
  1. UnoGrasp VLM predicts object name + point
  2. GroundedSAM segments using the predicted object NAME (text-prompted)
  3. GraspNet generates 6-DOF grasps on the full scene
  4. Filter grasps to those within the GroundedSAM mask
  5. Execute best grasp

This differs from our default UnoGrasp integration (agent.py) which uses
SAM3 point-prompted segmentation instead of GroundedSAM text-prompted.
"""

import os
from typing import Any, Dict, Optional, Callable

import cv2
import numpy as np
import torch

from unograsp.model import UnoGraspModel


def run_unograsp_gsam_episode(
    demo,
    target_name: str,
    target_obj_id: int,
    base_path: str,
    unograsp_model: UnoGraspModel,
    grounded_sam_model,
    graspnet_model,
    max_actions: int = 10,
    n_grasp_attempts: int = 2,
    verbose: bool = True,
    log_file=None,
    check_success_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Run one episode using UnoGrasp + GroundedSAM + GraspNet."""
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
    objects_removed = []
    action_history = []

    def _check_success(env, tid, fn):
        if fn:
            return fn(env, tid)
        return False

    try:
        demo.env.reset_robot()
        demo.update()

        manipulation_actions = 0
        max_vlm_steps = max_actions * 3
        consecutive_perception_fails = 0
        _MAX_CONSEC_PERCEPTION_FAILS = 6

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

            if verbose:
                print(f"\n  ── Step {step_idx+1} (grasps: {manipulation_actions}/{max_actions}) ──")
                print(f"  [UnoGrasp-GSAM] Querying for target: '{target_name}'")

            # ── 2. Query UnoGrasp VLM ──
            raw_output, points = unograsp_model.query(
                image=rgb,
                target_name=target_name,
                img_h=H,
                img_w=W,
                question_idx=step_idx,
            )

            if verbose:
                print(f"  [UnoGrasp-GSAM] Predicted points: {points}")

            if not points:
                consecutive_perception_fails += 1
                if verbose:
                    print(f"  [UnoGrasp-GSAM] No points predicted "
                          f"({consecutive_perception_fails}/{_MAX_CONSEC_PERCEPTION_FAILS})")
                if consecutive_perception_fails >= _MAX_CONSEC_PERCEPTION_FAILS:
                    fail_reason = "consecutive_perception_failures"
                    break
                step_idx += 1
                continue

            consecutive_perception_fails = 0
            px, py, obj_name = points[0]

            if verbose:
                print(f"  [UnoGrasp-GSAM] Object: '{obj_name}' at ({px}, {py})")

            # ── Grounding log (pixel-based, same as default UnoGrasp) ──
            if seg is not None:
                _py_clamp = min(max(int(py), 0), seg.shape[0] - 1)
                _px_clamp = min(max(int(px), 0), seg.shape[1] - 1)
                _grounded_obj_id = int(seg[_py_clamp, _px_clamp])
                _grounding_match = (_grounded_obj_id == target_obj_id)
                _is_target_directed = (obj_name.lower().strip() == target_name.lower().strip() or
                                       target_name.lower() in obj_name.lower())
                print(f"  [GROUNDING] pixel=({px},{py}), "
                      f"obj_id={_grounded_obj_id}, "
                      f"target_obj_id={target_obj_id}, "
                      f"match={_grounding_match}, "
                      f"target_directed={_is_target_directed}, "
                      f"predicted_name='{obj_name}'")

            # ── 3. GroundedSAM: text-prompted segmentation ──
            mask = grounded_sam_model.segment_best(rgb, obj_name)
            if mask is None:
                if verbose:
                    print(f"  [GroundedSAM] No mask for '{obj_name}' — trying with lower threshold")
                mask = grounded_sam_model.segment_best(
                    rgb, obj_name, box_threshold=0.15, text_threshold=0.15)

            if mask is None:
                consecutive_perception_fails += 1
                if verbose:
                    print(f"  [GroundedSAM] Segmentation failed for '{obj_name}'")
                step_idx += 1
                continue

            mask_pixels = int(mask.sum())
            if verbose:
                print(f"  [GroundedSAM] Mask: {mask_pixels}px")

            if mask_pixels < 50:
                if verbose:
                    print(f"  [GroundedSAM] Mask too small ({mask_pixels}px)")
                step_idx += 1
                continue

            # ── 4. Build point cloud from mask ──
            obs = demo.env.get_obs(pointcloud=True)
            pc_full = obs['points']  # (H*W, 3) robot frame
            mask_flat = mask.reshape(-1).astype(bool)

            # Ensure size match
            if len(mask_flat) != len(pc_full):
                # Resize mask to match pointcloud dims
                pc_h, pc_w = depth.shape[:2]
                mask_resized = cv2.resize(mask.astype(np.uint8),
                                          (pc_w, pc_h),
                                          interpolation=cv2.INTER_NEAREST)
                mask_flat = mask_resized.reshape(-1).astype(bool)

            pc_masked = pc_full[mask_flat]

            # Filter invalid points
            valid = np.isfinite(pc_masked).all(axis=1) & (pc_masked[:, 2] > 0.01)
            pc_masked = pc_masked[valid]

            if len(pc_masked) < 50:
                if verbose:
                    print(f"  [PC] Too few points ({len(pc_masked)})")
                step_idx += 1
                continue

            # ── 5. GraspNet on masked point cloud ──
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(
                np.ascontiguousarray(pc_masked.astype(np.float64)))

            # Add colors from RGB
            rgb_flat = rgb.reshape(-1, 3)
            if len(mask_flat) == len(rgb_flat):
                colors_masked = rgb_flat[mask_flat][valid] / 255.0
                pcd.colors = o3d.utility.Vector3dVector(
                    np.ascontiguousarray(colors_masked.astype(np.float64)))

            with torch.no_grad():
                grasp_poses = graspnet_model.grasp_detection(pcd, None)

            if grasp_poses is None or len(grasp_poses) == 0:
                if verbose:
                    print(f"  [GraspNet] No grasps generated")
                step_idx += 1
                continue

            # Take top N candidates
            top_poses = grasp_poses[:n_grasp_attempts]
            if verbose:
                print(f"  [GraspNet] {len(grasp_poses)} grasps, executing top {len(top_poses)}")

            # ── 6. Execute grasp ──
            demo.env.set_recording_motion(True)
            success_grasp, success_target = demo.env.put_grasps_in_tray_6dof(
                poses=top_poses)
            demo.env.set_recording_motion(False)

            manipulation_actions += 1
            grasp_attempts += 1

            if success_grasp:
                grasp_successes += 1
                objects_removed.append(obj_name)
                if verbose:
                    print(f"  ✓ Grasp succeeded — '{obj_name}' removed")
            else:
                if verbose:
                    print(f"  ✗ Grasp failed")

            action_history.append({
                "step": step_idx,
                "obj_name": obj_name,
                "pixel": (px, py),
                "mask_pixels": mask_pixels,
                "grasp_success": success_grasp,
                "n_grasp_candidates": len(grasp_poses),
            })

            step_idx += 1

        # ── Final success check ──
        if not task_success:
            task_success = _check_success(demo.env, target_obj_id, check_success_fn)
            if task_success:
                status = "success"
                if verbose:
                    print(f"  ✓✓ TARGET IN BASKET!")

        if not task_success and not fail_reason:
            if manipulation_actions >= max_actions:
                fail_reason = "budget_exhausted"
            elif step_idx >= max_vlm_steps:
                fail_reason = "max_vlm_steps"
            else:
                fail_reason = "unknown"

    except Exception as e:
        status = "error"
        fail_reason = repr(e)
        if verbose:
            import traceback
            traceback.print_exc()
    finally:
        demo.env.camera.stop_recording()
        # Save blend if available
        if hasattr(demo.env.camera, 'save_blend'):
            try:
                demo.env.camera.load_robot_into_scene()
                demo.env.camera.save_blend(f"{base_path}_scene.blend")
            except Exception:
                pass

    if task_success:
        status = "success"
        if verbose:
            print(f"  [UnoGrasp-GSAM] SUCCESS after {manipulation_actions} actions")
    else:
        if verbose:
            print(f"  [UnoGrasp-GSAM] FAILED — {manipulation_actions} actions, "
                  f"{grasp_successes} successful")

    return {
        "status": status,
        "task_success": task_success,
        "target_name": target_name,
        "total_vlm_steps": total_vlm_steps,
        "manipulation_actions": manipulation_actions,
        "grasp_attempts": grasp_attempts,
        "grasp_successes": grasp_successes,
        "push_attempts": 0,
        "push_successes": 0,
        "objects_removed": objects_removed,
        "action_history": action_history,
        "fail_reason": fail_reason,
    }
