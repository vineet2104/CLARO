#!/usr/bin/env python3
"""
Run UnoGrasp VLM inference on UnoBench test set.

Usage:
    python benchmarks/unobench/run_inference.py \
        --model_path checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small \
        --dataset_root benchmarks/unobench/data/images \
        --out_dir benchmarks/unobench/results

Resumes from where it left off if interrupted.
"""

import os
import sys
import re
import json
import argparse
from pathlib import Path

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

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


def build_messages(image_path: str, human_text: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": human_text},
            ],
        },
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to UnoGrasp model checkpoint")
    parser.add_argument("--dataset_json", type=str,
                        default="benchmarks/unobench/data/test_nlp_small.jsonl",
                        help="Path to test queries JSONL")
    parser.add_argument("--dataset_root", type=str,
                        default="benchmarks/unobench/data/images",
                        help="Root directory containing test images")
    parser.add_argument("--max_new_tokens", type=int, default=1500)
    parser.add_argument("--out_dir", type=str, default="benchmarks/unobench/results")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (1 for safety)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "predictions.jsonl"

    # Resume support
    done_indices = set()
    if results_path.exists():
        with open(results_path, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    done_indices.add(int(obj["index"]))
                except Exception:
                    pass
    print(f"[INFO] Resuming: {len(done_indices)} already completed.")

    # Load model
    print(f"[INFO] Loading model from {args.model_path}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.chat_template = processor.tokenizer.chat_template
    print("[INFO] Model loaded.")

    # Load test queries
    with open(args.dataset_json, "r") as f:
        items = [json.loads(line) for line in f if line.strip()]
    print(f"[INFO] {len(items)} test queries, {len(items) - len(done_indices)} remaining.")

    # Inference
    fout = open(results_path, "a", encoding="utf-8")
    dataset_root = Path(args.dataset_root)

    for idx, sample in enumerate(items):
        if idx in done_indices:
            continue

        # Extract human prompt
        conv = sample.get("conversations", [])
        human_text = None
        for c in conv:
            if c.get("from") in ("human", "user"):
                human_text = c.get("value", "").replace("<image>\n", "").strip()
                break
        if not human_text:
            continue

        # Get image path
        imgs = sample.get("image", [])
        if not imgs:
            continue
        img_rel = imgs[0]
        img_path = str(dataset_root / img_rel) if not os.path.isabs(img_rel) else img_rel
        if not os.path.exists(img_path):
            # Try without 'images/' prefix
            img_path = str(dataset_root / os.path.basename(img_rel))
        if not os.path.exists(img_path):
            print(f"  [WARN] Image not found: {img_rel}, skipping")
            continue

        # Get image_id and query_object
        image_id = sample.get("image_id")
        if image_id is None:
            m = re.search(r"image_(\d+)", img_rel)
            image_id = int(m.group(1)) if m else None

        query_object = sample.get("query_object")

        # Run inference
        messages = build_messages(img_path, human_text)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
            output = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

        if idx % 50 == 0:
            print(f"  [{idx}/{len(items)}] image_id={image_id}, query_object={query_object}")
            # Print first 100 chars of output
            print(f"    Output: {output[:100]}...")

        rec = {
            "index": idx,
            "image": img_rel,
            "image_id": image_id,
            "query_object": query_object,
            "human": human_text,
            "model_output": output,
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()

    fout.close()
    print(f"\n[DONE] Results written to {results_path}")
    print(f"  Total predictions: {len(items)}")


if __name__ == "__main__":
    main()
