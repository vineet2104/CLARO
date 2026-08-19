"""Utility functions for RoboDexVLM baseline.

Provides:
- langsam_segment: LangSAM text-prompted segmentation (reuses ThinkGrasp's actor)
- graspgen_on_mask: GraspGen 6-DoF grasp generation from a SAM mask
"""

import numpy as np
from typing import Optional, Tuple


def langsam_segment(langsam_actor, rgb: np.ndarray, label: str,
                    verbose: bool = True) -> Optional[np.ndarray]:
    """Segment an object using LangSAM (text-prompted).

    Args:
        langsam_actor: Ray actor for LangSAM (from ThinkGrasp integration).
        rgb: (H, W, 3) uint8 RGB image.
        label: Text label/description of the object to segment.
        verbose: Print diagnostics.

    Returns:
        (H, W) bool mask of the largest detected segment, or None if not found.
    """
    import ray
    from PIL import Image

    try:
        # LangSAM actor expects PIL image
        pil_image = Image.fromarray(rgb)
        # predict returns (masks_tensor, boxes, phrases, logits)
        masks_tensor, boxes, phrases, logits = ray.get(
            langsam_actor.predict.remote(pil_image, label)
        )

        if masks_tensor is None or len(masks_tensor) == 0:
            if verbose:
                print(f"  [LangSAM] No masks for '{label}'")
            return None

        # Convert torch tensor to numpy: (N, H, W)
        if hasattr(masks_tensor, 'cpu'):
            masks_np = masks_tensor.cpu().numpy()
        else:
            masks_np = np.array(masks_tensor)

        if len(masks_np) == 0:
            if verbose:
                print(f"  [LangSAM] Empty masks tensor for '{label}'")
            return None

        # Take the largest mask
        mask_areas = [m.sum() for m in masks_np]
        best_idx = int(np.argmax(mask_areas))
        mask = masks_np[best_idx].astype(bool)

        if verbose:
            print(f"  [LangSAM] Found '{label}': mask {mask.sum()} px "
                  f"({len(masks_np)} candidates, using largest)")

        return mask

    except Exception as e:
        if verbose:
            print(f"  [LangSAM] Error segmenting '{label}': {e}")
        return None


def graspgen_on_mask(
    graspgen_sampler,
    camera,
    cam2rb: np.ndarray,
    mask: np.ndarray,
    verbose: bool = True,
) -> Optional[np.ndarray]:
    """Run GraspGen on a masked region to get a 6-DoF grasp pose.

    Args:
        graspgen_sampler: Loaded GraspGenSampler.
        camera: Camera object with depth access.
        cam2rb: (4, 4) camera-to-robot-base transform.
        mask: (H, W) bool mask of the target object.
        verbose: Print diagnostics.

    Returns:
        (4, 4) grasp pose in robot base frame, or None if no valid grasp found.
    """
    from tools import _build_pc_from_mask, _run_graspgen, _TABLE_Z

    # Build point cloud from mask
    pc_robot = _build_pc_from_mask(camera, cam2rb, mask)
    if len(pc_robot) < 50:
        if verbose:
            print(f"  [GraspGen] Too few points ({len(pc_robot)}) — skipping")
        return None

    # Run GraspGen
    grasps_np, confs_np = _run_graspgen(pc_robot, graspgen_sampler)
    if len(grasps_np) == 0:
        if verbose:
            print(f"  [GraspGen] No grasps generated")
        return None

    # Filter by approach angle (≤60° from vertical) and table clearance
    best_pose = None
    best_score = -1.0

    for i in range(len(grasps_np)):
        pose = grasps_np[i]
        approach = pose[:3, 2]
        angle = np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))
        if angle > 60.0:
            continue
        if pose[2, 3] < _TABLE_Z:
            continue
        # Score: prefer most vertical, then highest confidence
        score = (60.0 - angle) * 0.01 + float(confs_np[i])
        if score > best_score:
            best_score = score
            best_pose = pose

    if best_pose is None:
        if verbose:
            print(f"  [GraspGen] No valid grasps after filtering "
                  f"({len(grasps_np)} raw)")
        return None

    if verbose:
        angle = np.degrees(np.arccos(np.clip(-best_pose[:3, 2][2], -1, 1)))
        print(f"  [GraspGen] Best grasp: angle={angle:.1f}°, "
              f"score={best_score:.3f}")

    return best_pose
