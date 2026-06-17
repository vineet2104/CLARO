"""
unograsp/model.py — UnoGrasp VLM inference (Qwen2.5-VL finetuned for obstruction reasoning).

The model takes an RGB image + target object name and returns:
  - 2D point(s) in normalized (0-1000) coordinates of the object to remove first
  - If target is not occluded, returns target's own coordinates

Output format: <think>...</think><answer>[<points x y>name</points>, ...]</answer>
"""

import re
import os
from typing import List, Tuple, Optional

import torch
import numpy as np

# Regex to parse model output
ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
ANSWER_POINTS_RE = re.compile(
    r"<points\s+([\d\.]+)\s+([\d\.]+)>(.*?)</points>", re.IGNORECASE
)

SYSTEM_PROMPT = (
    "You are an assistant specialized in robotic grasp planning based on occlusion reasoning. "
    "When asked which object must be removed first to grasp a specific target object in a single image:\n\n"
    "- If the target object is not occluded, return the target object's name/description and its coordinates.\n"
    "- If the target object has one occlusion path, reason step-by-step along that path, include the occlusion ratio for each occlusion relation when available, and end with the top-most object that must be removed first. "
    "Each reasoning step must reference objects with explicit (x,y) coordinates.\n"
    "- If the target object has multiple occlusion paths, reason step by step for each path separately, and include all distinct top-most occluding objects in the final answer.\n"
    "- All reasoning must be enclosed within a single pair of <think>...</think> tags.\n"
    "- The final answer must be enclosed in <answer>...</answer> tags and formatted strictly as:\n"
    "  <answer>[<points x y>object name</points>, ...]</answer>\n"
)

# Question templates (randomly chosen for variety, matching UnoGrasp training)
QUESTION_TEMPLATES = [
    "Which object must be removed first to grasp the {target}?",
    "I want to grasp the {target}. What should I remove first?",
    "To pick up the {target}, which object is blocking it?",
    "What is the first object I need to grasp to reach the {target}?",
    "To grasp the {target}, which object is on top of it?",
    "What object should be removed before grasping the {target}?",
    "Before I grasp the {target}, what must be removed?",
    "Identify the object occluding the {target}.",
]


class UnoGraspModel:
    """Wrapper around the UnoGrasp finetuned Qwen2.5-VL model."""

    def __init__(self, model_path: str, device: str = "cuda:0", max_new_tokens: int = 1500):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        print(f"[UnoGrasp] Loading model from {model_path}...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": 0} if device.startswith("cuda") else "auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.chat_template = self.processor.tokenizer.chat_template
        self.max_new_tokens = max_new_tokens
        self.device = device
        print("[UnoGrasp] Model loaded.")

    def query(
        self,
        image: np.ndarray,
        target_name: str,
        img_h: int = None,
        img_w: int = None,
        question_idx: int = 0,
    ) -> Tuple[str, List[Tuple[int, int, str]]]:
        """
        Query UnoGrasp for obstruction reasoning.

        Args:
            image: RGB numpy array (H, W, 3), uint8
            target_name: Name of the target object to grasp
            img_h, img_w: Image dimensions (inferred if None)
            question_idx: Index into QUESTION_TEMPLATES (use step count for variety)

        Returns:
            raw_output: Full model output string
            points: List of (px, py, object_name) in PIXEL coordinates
        """
        from qwen_vl_utils import process_vision_info
        from PIL import Image

        if img_h is None:
            img_h, img_w = image.shape[:2]

        # Build question
        q_idx = question_idx % len(QUESTION_TEMPLATES)
        question = QUESTION_TEMPLATES[q_idx].format(target=target_name)

        # Save image temporarily for qwen_vl_utils (it needs a path)
        tmp_path = "/tmp/_unograsp_query.png"
        Image.fromarray(image).save(tmp_path)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": tmp_path},
                    {"type": "text", "text": question},
                ],
            },
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
            output = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]

        # Parse output
        points = self._parse_points(output, img_h, img_w)
        return output, points

    @staticmethod
    def _parse_points(
        output: str, img_h: int, img_w: int
    ) -> List[Tuple[int, int, str]]:
        """
        Parse <answer><points x y>name</points></answer> from model output.
        Converts normalized (0-1000) coords to pixel coords.

        Returns list of (px, py, object_name) tuples.
        """
        m = ANSWER_TAG_RE.search(output or "")
        if not m:
            return []

        raw_points = ANSWER_POINTS_RE.findall(m.group(1))
        pixel_points = []
        for x_str, y_str, name in raw_points:
            # Qwen2.5-VL uses 0-1000 normalized coordinates
            nx, ny = float(x_str), float(y_str)
            px = int(round(nx / 1000.0 * img_w))
            py = int(round(ny / 1000.0 * img_h))
            # Clamp to image bounds
            px = max(0, min(px, img_w - 1))
            py = max(0, min(py, img_h - 1))
            pixel_points.append((px, py, name.strip()))

        return pixel_points
