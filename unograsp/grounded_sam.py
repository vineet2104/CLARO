"""
GroundedSAM integration for UnoGrasp baseline.

Implements the original UnoGrasp robot experiment pipeline:
  UnoGrasp VLM → object name → GroundingDINO (text detection) → SAM (segmentation) → mask

This matches the authors' description:
  "We utilize GraspNet to generate a dense set of candidate 6-DoF grasp poses (SE(3))
   globally across the scene, and GroundedSAM to filter and select the specific poses
   associated with the object mask predicted by the VLM."

Weight downloads (one-time):
    mkdir -p checkpoints/grounded_sam
    # GroundingDINO SwinT
    wget -P checkpoints/grounded_sam https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
    # SAM ViT-H
    wget -P checkpoints/grounded_sam https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
"""

import os
import numpy as np
import torch
from PIL import Image

# Paths to weights (download if not present)
_GDINO_CONFIG = os.path.join(
    os.path.dirname(__file__), "..",
    # Use installed package config
)
_GDINO_WEIGHTS = "checkpoints/grounded_sam/groundingdino_swint_ogc.pth"
_SAM_WEIGHTS = "checkpoints/grounded_sam/sam_vit_h_4b8939.pth"
_SAM_MODEL_TYPE = "vit_h"


def _find_gdino_config():
    """Find GroundingDINO config from installed package."""
    import groundingdino
    pkg = os.path.dirname(groundingdino.__file__)
    cfg = os.path.join(pkg, "config", "GroundingDINO_SwinT_OGC.py")
    if os.path.exists(cfg):
        return cfg
    raise FileNotFoundError(f"GroundingDINO config not found at {cfg}")


class GroundedSAM:
    """GroundedSAM: GroundingDINO + SAM for text-prompted segmentation."""

    def __init__(self, gdino_weights=None, sam_weights=None,
                 box_threshold=0.3, text_threshold=0.25, device="cuda"):
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

        gdino_weights = gdino_weights or _GDINO_WEIGHTS
        sam_weights = sam_weights or _SAM_WEIGHTS

        if not os.path.exists(gdino_weights):
            raise FileNotFoundError(
                f"GroundingDINO weights not found: {gdino_weights}\n"
                f"Download: wget -P checkpoints/grounded_sam "
                f"https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
            )
        if not os.path.exists(sam_weights):
            raise FileNotFoundError(
                f"SAM weights not found: {sam_weights}\n"
                f"Download: wget -P checkpoints/grounded_sam "
                f"https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
            )

        # Load GroundingDINO
        from groundingdino.util.inference import load_model
        config_path = _find_gdino_config()
        self.gdino = load_model(config_path, gdino_weights, device=device)
        print(f"[GroundedSAM] GroundingDINO loaded from {gdino_weights}")

        # Load SAM
        from segment_anything import sam_model_registry, SamPredictor
        sam = sam_model_registry[_SAM_MODEL_TYPE](checkpoint=sam_weights)
        sam.to(device)
        self.sam_predictor = SamPredictor(sam)
        print(f"[GroundedSAM] SAM ({_SAM_MODEL_TYPE}) loaded from {sam_weights}")

    def segment(self, image: np.ndarray, text_prompt: str,
                box_threshold=None, text_threshold=None):
        """
        Segment objects matching text_prompt in the image.

        Args:
            image: (H, W, 3) uint8 RGB numpy array
            text_prompt: text query (e.g., "red mug")
            box_threshold: detection confidence threshold
            text_threshold: text similarity threshold

        Returns:
            dict with keys:
                masks: list of (H, W) bool masks
                boxes: (N, 4) xyxy boxes
                scores: (N,) confidence scores
                phrases: list of detected phrases
        """
        from groundingdino.util.inference import predict
        import groundingdino.datasets.transforms as T

        box_thresh = box_threshold or self.box_threshold
        text_thresh = text_threshold or self.text_threshold

        # Prepare image for GroundingDINO
        pil_image = Image.fromarray(image)
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        image_transformed, _ = transform(pil_image, None)

        # Run GroundingDINO
        boxes, logits, phrases = predict(
            model=self.gdino,
            image=image_transformed,
            caption=text_prompt,
            box_threshold=box_thresh,
            text_threshold=text_thresh,
            device=self.device,
        )

        if len(boxes) == 0:
            return {"masks": [], "boxes": np.zeros((0, 4)), "scores": np.array([]),
                    "phrases": []}

        # Convert normalized boxes to pixel coords
        H, W = image.shape[:2]
        boxes_pixel = boxes.cpu().numpy() * np.array([W, H, W, H])

        # Run SAM with box prompts
        self.sam_predictor.set_image(image)
        masks = []
        for box in boxes_pixel:
            # SAM expects xyxy format
            input_box = box[None, :]  # (1, 4)
            mask, _, _ = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box,
                multimask_output=False,
            )
            masks.append(mask[0])  # (H, W) bool

        return {
            "masks": masks,
            "boxes": boxes_pixel,
            "scores": logits.cpu().numpy(),
            "phrases": phrases,
        }

    def segment_best(self, image: np.ndarray, text_prompt: str, **kwargs):
        """Get the single best mask for the text prompt."""
        result = self.segment(image, text_prompt, **kwargs)
        if not result["masks"]:
            return None
        # Return highest-confidence mask
        best_idx = result["scores"].argmax()
        return result["masks"][best_idx]
