"""
tools.py — Perception, manipulation & prompt-formatting tools
================================================================

Provides the 5 VLM tools (perceive_get_obstructors was removed):

  Perception (RoboRefer/Molmo + SAM3):
    - perceive_scene            — full scan; VLM lists objects → point → segment.
                                  Non-object labels (table, floor, …) are auto-
                                  filtered via FILTER_OUT_LABELS before pointing.
    - perceive_find_object      — multi-instance: returns ALL visible instances of
                                  a named object with IoU > 0.7 deduplication.

  Manipulation (GraspGen 6-DOF + push):
    - execute_grasp_and_remove  — 3×6-DOF attempts, angle-first ranking,
                                  90° finger offset, mask dilation, SAM3
                                  re-perception between retries.
    - execute_push              — closed-gripper sweep in an image-relative
                                  direction (left/right/up/down).
    - (answer_question is handled in the demo loop, not here.)

  Prompt formatting (structured state blocks for the per-turn prompt):
    - build_perception_meta     — structured dict from perception results
                                  (labels, centroids on [0,1000] grid, quadrants).
    - format_perception_yaml    — YAML-style text block sent to the VLM.
    - format_scene_state        — world model: goal, known objects, removed
                                  objects, attempts summary, open unknowns.
    - format_agent_notes        — VLM's own plan / belief scratchpad.
    - format_recent_actions     — last N=2 actions, verbatim with reasoning.
    - format_longterm_summary   — compressed tool-usage tally.

  Helpers:
    - Non-object filter: FILTER_OUT_LABELS, _is_non_object(), _filter_non_objects()
    - compute_centroid_rowcol(), compute_quadrant()  — mask geometry on [0,1000] grid
    - draw_ab_markers           — A/B marker overlay for same_attribute / relative_size
    - save_gt_annotated_image   — GT bounding-box debug image (not sent to VLM)
    - format_marker_mapping, format_action_history  — legacy text formatters
    - build_sam_occupancy       — combined binary SAM mask for push ray-tracing
    - re_perceive_object        — SAM3 re-prompt using GT seg centroid

  Model loading:
    - load_molmo_model, load_roborefer_model, load_sam3_model
    - set_pointing_backend      — switch between 'roborefer' (default) and 'molmo'
    - set_finger_offset         — set GraspGen finger rotation offset
"""

import os
import re
import numpy as np
import cv2
import torch
from PIL import Image
from typing import Dict, List, Tuple, Optional

from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    GenerationConfig,
    BitsAndBytesConfig,
)

# Disable ultralytics hub sync/telemetry before importing SAM.
os.environ.setdefault("YOLO_TELEMETRY", "false")
from ultralytics import SAM
from ultralytics.utils import SETTINGS as _ULTRALYTICS_SETTINGS
_ULTRALYTICS_SETTINGS["sync"] = False

from models import call_model

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOLMO_MODEL_NAME = "allenai/Molmo-7B-D-0924"
MOLMO_CACHE_DIR = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
ROBOREFER_MODEL_NAME = "Zhoues/RoboRefer-8B-SFT"
ROBOREFER_REPO_DIR = os.path.join(os.path.dirname(__file__), "third_party", "roborefer")
SAM3_WEIGHTS = os.path.join(os.path.dirname(__file__), "third_party", "sam3", "sam3.pt")

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts", "vlm_demo")

# RoboRefer prompt suffix — the model is sensitive to this exact phrasing
ROBOREFER_POINT_SUFFIX = (
    "Your answer should be formatted as a list of tuples, i.e. [(x1, y1)], "
    " where each tuple contains the x and y coordinates of a point satisfying "
    "the conditions above. The coordinates should be between 0 and 1, indicating "
    "the normalized pixel locations of the points in the image."
)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_molmo_model(
    model_name: str = MOLMO_MODEL_NAME,
    cache_dir: str = MOLMO_CACHE_DIR,
    device: Optional[torch.device] = None,
):
    """Load Molmo-7B-D with 4-bit quantisation.  Returns (processor, model)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Molmo model: {model_name}")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True, cache_dir=cache_dir,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
        device_map={"": str(device)},
        low_cpu_mem_usage=True,
        cache_dir=cache_dir,
    )
    model.eval()
    print("Skipping torch.compile (incompatible with Molmo's variable-length inputs).")
    model._supports_default_dynamic_cache = lambda: False
    print("Molmo model loaded successfully.")
    return processor, model


def load_sam3_model(weights_path: str = SAM3_WEIGHTS) -> SAM:
    """Load SAM3 model for point-prompted segmentation."""
    print(f"Loading SAM3 model from {weights_path}...")
    sam_model = SAM(weights_path)
    print("SAM3 model loaded successfully.")
    return sam_model


def load_roborefer_model(
    model_name: str = ROBOREFER_MODEL_NAME,
    cache_dir: str = MOLMO_CACHE_DIR,
    device: Optional[torch.device] = None,
):
    """Load RoboRefer-8B-SFT.  Returns ``(None, model)`` — processor slot is
    ``None`` so the caller signature stays compatible with Molmo.

    The RoboRefer repo must be at ``ROBOREFER_REPO_DIR`` (default:
    ``<project>/RoboRefer``).  It is added to ``sys.path`` on first call.
    """
    import sys
    if ROBOREFER_REPO_DIR not in sys.path:
        sys.path.insert(0, ROBOREFER_REPO_DIR)

    # Resolve the snapshot path from the HF cache
    from huggingface_hub import snapshot_download
    model_path = snapshot_download(
        repo_id=model_name,
        cache_dir=os.path.join(cache_dir, "hub") if not cache_dir.endswith("hub") else cache_dir,
    )
    print(f"Loading RoboRefer model from: {model_path}")

    import llava as _llava                      # noqa: reimport from RoboRefer
    from llava import conversation as _clib

    model = _llava.load(model_path)
    _clib.default_conversation = _clib.conv_templates["auto"].copy()
    print("RoboRefer model loaded successfully.")
    # Return (None, model) to keep the same 2-tuple interface as load_molmo_model
    return None, model


# ---------------------------------------------------------------------------
# RoboRefer helpers
# ---------------------------------------------------------------------------

def get_roborefer_output(
    image: Image.Image, _processor, model, prompt: str,
) -> str:
    """Run RoboRefer inference on a PIL image.

    ``_processor`` is ignored (kept for API parity with ``get_molmo_output``).
    The prompt is automatically appended with the coordinate-format suffix
    that RoboRefer is trained to expect.
    """
    import sys, tempfile
    if ROBOREFER_REPO_DIR not in sys.path:
        sys.path.insert(0, ROBOREFER_REPO_DIR)
    from llava.media import Image as LlavaImage

    # RoboRefer expects a file path, not a PIL object — write to a temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        image.save(tmp.name)
        full_prompt = [LlavaImage(tmp.name), prompt + ROBOREFER_POINT_SUFFIX]
        with torch.no_grad(), torch.inference_mode():
            answer = model.generate_content(full_prompt)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        os.unlink(tmp.name)
    return answer


def parse_roborefer_points(
    text: str, image_size: Tuple[int, int],
) -> List[dict]:
    """Parse RoboRefer output ``[(x1, y1), ...]`` into ``[{label, x, y}, ...]``.

    Coordinates are normalised to [0, 1]; we convert to pixel coords.
    """
    width, height = image_size
    detections: List[dict] = []
    # Try to find all (x, y) float pairs in the response
    matches = re.findall(
        r'\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)', text,
    )
    for x_str, y_str in matches:
        x_norm, y_norm = float(x_str), float(y_str)
        # RoboRefer outputs normalised [0, 1] coords
        if x_norm <= 1.0 and y_norm <= 1.0:
            px = int(x_norm * width)
            py = int(y_norm * height)
        else:
            # Fallback: already pixel coords
            px, py = int(x_norm), int(y_norm)
        detections.append({"label": "object", "x": px, "y": py})
    return detections


# ---------------------------------------------------------------------------
# Pointing backend dispatch
# ---------------------------------------------------------------------------

# Module-level flag: "molmo", "roborefer", or "vlm".  Set by demo.py at startup.
_pointing_backend: str = "molmo"
# When backend == "vlm", the main VLM (same model as the agent) acts as
# the pointer.  demo.py sets ``_vlm_pointer_model_name`` once at startup.
_vlm_pointer_model_name: str = ""


def set_pointing_backend(backend: str, vlm_model_name: str = "") -> None:
    """Set the active pointing backend.

    Valid values:
        'molmo'     — local Molmo-7B-D
        'roborefer' — local RoboRefer-8B-SFT
        'vlm'       — delegate pointing to a fixed VLM (``vlm_model_name``)

    When ``backend == "vlm"``, the model identified by ``vlm_model_name``
    answers pointing queries.  Historically this was the same model as
    the agent's planner ("planner-as-pointer"), but the canonical
    benchmark now PINS this to ``gcp/google/gemini-3.1-pro-preview``
    so every model under test (Claude, Qwen, GPT-5.x, Gemini-Robotics-
    ER, ...) shares the SAME pointing tool.  This isolates planning
    ability from per-model pointing accuracy and makes cross-model
    comparisons fair.

    Callers in ``demo.py`` / ``demo_conversational.py`` pass
    ``args.pointing_vlm_model`` here, which itself defaults to
    ``gcp/google/gemini-3.1-pro-preview``.  See README § "Pointing
    backend" and the conversational-eval docs.
    """
    global _pointing_backend, _vlm_pointer_model_name
    assert backend in ("molmo", "roborefer", "vlm"), \
        f"Unknown pointing backend: {backend}"
    _pointing_backend = backend
    if backend == "vlm":
        if not vlm_model_name:
            raise ValueError(
                "pointing_model='vlm' requires vlm_model_name to be passed "
                "to set_pointing_backend().")
        _vlm_pointer_model_name = vlm_model_name


def get_pointing_output(
    image: Image.Image, processor, model, prompt: str,
) -> str:
    """Dispatch to the active pointing backend."""
    if _pointing_backend == "roborefer":
        return get_roborefer_output(image, processor, model, prompt)
    if _pointing_backend == "vlm":
        return get_vlm_pointer_output(image, prompt)
    return get_molmo_output(image, processor, model, prompt)


def parse_pointing_output(
    text: str, image_size: Tuple[int, int],
) -> List[dict]:
    """Parse point output from the active pointing backend."""
    if _pointing_backend == "roborefer":
        return parse_roborefer_points(text, image_size)
    if _pointing_backend == "vlm":
        return parse_vlm_pointer_points(text, image_size)
    return parse_molmo_points(text, image_size)


# ---------------------------------------------------------------------------
# Molmo helpers
# ---------------------------------------------------------------------------

def get_molmo_output(image: Image.Image, processor, model, prompt: str) -> str:
    """Run Molmo inference on a PIL image.  Returns generated text."""
    with torch.no_grad(), torch.inference_mode():
        inputs = processor.process(images=[image], text=prompt)
        model_device = next(model.parameters()).device
        model_dtype = next(model.parameters()).dtype
        inputs = {
            k: v.to(model_device,
                     dtype=model_dtype if v.dtype.is_floating_point else v.dtype
                     ).unsqueeze(0)
            for k, v in inputs.items()
        }
        output = model.generate_from_batch(
            inputs,
            GenerationConfig(
                max_new_tokens=512, do_sample=True,
                temperature=0.7, top_p=0.9, top_k=50,
                stop_strings="<|endoftext|>",
                pad_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
            ),
            tokenizer=processor.tokenizer,
        )
        generated_tokens = output[0, inputs["input_ids"].size(1):]
        generated_text = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return generated_text


def parse_molmo_points(text: str, image_size: Tuple[int, int]) -> List[dict]:
    """Parse Molmo point output into [{label, x, y}, ...]."""
    width, height = image_size
    detections: List[dict] = []

    # Pattern 1: XML point tags
    matches = re.findall(
        r'<point\s+x="([\d.]+)"\s+y="([\d.]+)"[^>]*>([^<]*)</point>',
        text, re.IGNORECASE,
    )
    if matches:
        for x_pct, y_pct, label in matches:
            x = int(float(x_pct) / 100.0 * width)
            y = int(float(y_pct) / 100.0 * height)
            if label.strip():
                detections.append({"label": label.strip(), "x": x, "y": y})
        return detections

    # Pattern 2: alt-attribute form
    matches = re.findall(
        r'x="([\d.]+)"\s+y="([\d.]+)"\s+alt="([^"]*)"', text, re.IGNORECASE,
    )
    if matches:
        for x_pct, y_pct, label in matches:
            detections.append({
                "label": label.strip() or "object",
                "x": int(float(x_pct) / 100.0 * width),
                "y": int(float(y_pct) / 100.0 * height),
            })
        return detections

    # Pattern 3: "label: (x, y)"
    matches = re.findall(
        r'([A-Za-z_\s]+?)(?::\s*|at\s*)\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)', text,
    )
    if matches:
        for label, x_str, y_str in matches:
            x, y = float(x_str), float(y_str)
            if x <= 100 and y <= 100:
                x, y = int(x / 100.0 * width), int(y / 100.0 * height)
            else:
                x, y = int(x), int(y)
            if label.strip():
                detections.append({"label": label.strip(), "x": x, "y": y})
        return detections

    return detections


# ---------------------------------------------------------------------------
# VLM-as-pointer backend (FIXES_FOR_April18 P1-2)
# ---------------------------------------------------------------------------

VLM_POINTER_SYSTEM = (
    "You are a visual localisation assistant.  When given an image and the "
    "name of a target object, decide whether the object is clearly present "
    "and, if so, return its centre point as normalized coordinates on a "
    "0–1000 grid.  Row 0 is the top, row 1000 is the bottom; col 0 is the "
    "left edge, col 1000 is the right edge.\n\n"
    "Output STRICT JSON on a single line — one of:\n"
    '  {"found": true, "row": <int>, "col": <int>, "confidence": "high"|"medium"|"low"}\n'
    "  if the object is clearly present (use confidence to express certainty), OR\n"
    '  {"found": false, "reason": "<what you actually see at the closest candidate location>"}\n'
    "  if the object is NOT present, only something resembling it is visible, "
    "or you are unsure.\n\n"
    "It is better to return found=false with an honest reason than to point "
    "at the nearest plausible object that is not actually the target.  "
    "Do not wrap your answer in markdown, code fences, or any other text."
)


def get_vlm_pointer_output(image: Image.Image, prompt: str) -> str:
    """Ask the main VLM to point to a named object.

    ``prompt`` is the Molmo/RoboRefer-style phrasing, e.g.
    ``"Point to the blue phillips box."``  We re-phrase it to request the
    strict JSON format documented in ``VLM_POINTER_SYSTEM`` and forward
    the image + prompt to the main ``call_model`` router.
    """
    if not _vlm_pointer_model_name:
        raise RuntimeError(
            "VLM pointer backend is active but _vlm_pointer_model_name is "
            "unset.  Call set_pointing_backend('vlm', vlm_model_name=...) "
            "first.")

    # Strip the stock "Point to the " prefix if present so the user prompt
    # reads as a direct query.
    label_query = prompt
    for _p in ("Point to the ", "Point to "):
        if label_query.startswith(_p):
            label_query = label_query[len(_p):]
            break
    label_query = label_query.rstrip(".").strip()

    user_prompt = (
        f"Target object: {label_query}.\n"
        f"Look carefully at the image.  Is this object clearly present?\n"
        f'If YES: {{"found": true, "row": <int 0-1000>, "col": <int 0-1000>, '
        f'"confidence": "high"|"medium"|"low"}}\n'
        f'If NO or UNSURE: {{"found": false, "reason": "<what you see instead>"}}'
    )

    if isinstance(image, Image.Image):
        rgb = np.asarray(image)
    else:
        rgb = image  # already numpy array

    try:
        # Pointer calls need reasoning enabled so the model can evaluate
        # whether the target is truly present (not just the nearest
        # visual match).  With disable_thinking=True the model was
        # forced to emit coordinates without the internal sanity check,
        # leading to false positives on absent objects (see analysis:
        # ep 026, ep 029).  n_tokens=4096 gives headroom for thinking.
        response = call_model(
            images=[rgb],
            prompt=user_prompt,
            system_prompt=VLM_POINTER_SYSTEM,
            model_name=_vlm_pointer_model_name,
            temp=0.0, n_tokens=4096,
            disable_thinking=False,
        )
    except Exception as e:
        # Propagate as empty-string so callers treat it as "no point".
        print(f"[VLM-pointer] call_model failed: {e}")
        return ""
    return response or ""


def parse_vlm_pointer_points(
    text: str, image_size: Tuple[int, int],
) -> List[dict]:
    """Parse a ``{"row": R, "col": C}`` JSON blob into ``[{label, x, y}]``.

    ``row`` / ``col`` are in a 0–1000 grid; we rescale to pixel coords.
    Returns an empty list when the point is (-1, -1) or the JSON cannot
    be parsed.
    """
    if not text:
        return []
    width, height = image_size

    # Pull the first balanced JSON object out of the response — the VLM
    # occasionally wraps it in backticks or adds stray prose.
    import json as _json
    import re as _re

    def _truncation_note(raw: str) -> str:
        # Short diagnostic to print when the JSON is unterminated: the
        # VLM likely ran out of output-token budget, not a bad prompt.
        return (f"[VLM-pointer] unterminated JSON — response was "
                f"{len(raw)} chars, ends with: "
                f"{raw[-80:]!r}")

    obj = None
    start = text.find("{")
    if start >= 0:
        depth = 0
        end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end >= 0:
            try:
                obj = _json.loads(text[start:end])
            except Exception:
                obj = None

    # Fallback #1: unterminated JSON (e.g. ``{"row": 450, "col":`` —
    # happens when the output-token budget is too tight for reasoning
    # models).  Scan the raw text for the two integers directly.
    # Fallback #2: plain "row=450, col=300"-style output.
    if obj is None:
        # Match ``"row": 450`` / ``row = 450`` / ``row 450`` etc.
        row_match = _re.search(
            r"(?i)\brow\b\s*[=:\-]?\s*(-?\d{1,4})", text)
        col_match = _re.search(
            r"(?i)\bcol(?:umn)?\b\s*[=:\-]?\s*(-?\d{1,4})", text)
        if row_match and col_match:
            try:
                row = int(row_match.group(1))
                col = int(col_match.group(1))
                obj = {"row": row, "col": col}
                print(f"[VLM-pointer] recovered from malformed response "
                      f"via regex: row={row}, col={col}")
            except (TypeError, ValueError):
                obj = None
        if obj is None:
            print(_truncation_note(text))
            return []

    # ── Handle found: false (abstention) ──
    found_flag = obj.get("found")
    if found_flag is not None and not found_flag:
        reason = obj.get("reason", "unknown")
        print(f"[VLM-pointer] NOT FOUND — reason: {reason}")
        return []

    row = obj.get("row")
    col = obj.get("col")
    try:
        row = int(row)
        col = int(col)
    except (TypeError, ValueError):
        print(f"[VLM-pointer] JSON parsed but row/col non-integer: {obj!r}")
        return []

    # Sentinel for "not visible" (legacy format).
    if row < 0 or col < 0:
        return []

    # Extract confidence (default to "medium" for backwards compat)
    confidence = obj.get("confidence", "medium")

    # Clamp into [0, 1000] then rescale to pixels.
    row = max(0, min(1000, row))
    col = max(0, min(1000, col))
    y = int(round(row / 1000.0 * max(height - 1, 1)))
    x = int(round(col / 1000.0 * max(width - 1, 1)))
    return [{"label": "", "x": x, "y": y, "confidence": confidence}]


# ---------------------------------------------------------------------------
# Perception pipelines
# ---------------------------------------------------------------------------

VLM_IDENTIFY_SYSTEM = (
    "You are a visual perception assistant.  When given a top-down image of "
    "objects on a table, identify every separate physical object and provide "
    "its approximate centre point on a normalised 0–1000 grid (row 0 = top, "
    "row 1000 = bottom; col 0 = left, col 1000 = right).\n\n"
    "IMPORTANT RULES:\n"
    "- List every separate physical object as an INDIVIDUAL INSTANCE.\n"
    "- If you see multiple visually identical objects (e.g. 4 identical white "
    "boxes), list EACH ONE separately with its own name and centre point — "
    "do NOT collapse duplicates.\n"
    "- Use the most specific name you can read from visible labels/branding. "
    "If no label is legible, use a short generic descriptive name.\n"
    "- Do NOT include the table surface, floor, shadows, or background.\n"
    '- For each object, rate your confidence: "high" if you can clearly see '
    'and identify it, "low" if it is partially occluded or you are unsure '
    'what it is, "medium" otherwise.\n\n'
    "Return STRICT JSON — an array of objects, one per physical item:\n"
    '[{"name": "short name", "row": <int>, "col": <int>, "confidence": "high"|"medium"|"low"}, ...]\n'
    "No markdown, code fences, or any other text outside the JSON array."
)

VLM_OBSTRUCT_SYSTEM = (

    "You are a visual perception assistant helping a robot arm uncover a hidden object. "
    "When given an image and told which object is hidden, list only the objects that are "
    "most likely physically blocking or on top of the hidden object. "
    "Return only a comma-separated list of short lowercase object names. "
    "Do not include explanations or any other text."
)


def _get_object_labels_from_vlm(
    rgb: np.ndarray, model_name: str, verbose: bool = True,
) -> List[str]:
    """Ask the VLM to enumerate visible objects.  Returns a list of names.

    .. deprecated::
        Use :func:`_get_object_labels_and_points_from_vlm` for the
        combined call that returns both labels and points.  This legacy
        function is kept for backwards compat with non-VLM pointing
        backends.
    """
    response = call_model(
        images=[rgb],
        prompt=(
            "List every separate physical object you can see in this image "
            "as individual instances.  If there are multiple identical "
            "objects, list each one separately.  Return only a "
            "comma-separated list of short lowercase names."
        ),
        system_prompt=(
            "You are a visual perception assistant. "
            "When given an image, return only a comma-separated list of "
            "every separate physical object you can see, as individual "
            "instances (do not collapse duplicates). Use short, lowercase "
            "names. Do not include the table, floor, or background."
        ),
        model_name=model_name, temp=0.0, n_tokens=16384,
        disable_thinking=False,
    )
    if verbose:
        print(f"[VLM-identify] Raw response: {response.strip()}")
    return [l.strip() for l in response.split(",") if l.strip()]


def _get_object_labels_and_points_from_vlm(
    rgb: np.ndarray, model_name: str, verbose: bool = True,
) -> List[dict]:
    """Combined call: VLM returns object names AND centre points together.

    Returns a list of ``{"name": str, "row": int, "col": int}`` dicts
    (normalised 0–1000 grid).  Non-object labels are filtered out.

    This eliminates the separate per-label pointing call in perceive_scene
    when ``pointing_model=vlm``, so labels and points are naturally tied
    and instance enumeration is reliable.
    """
    import json as _json

    response = call_model(
        images=[rgb],
        prompt=(
            "List every separate physical object on the table with its "
            "centre point.  If you see multiple identical objects, list "
            "each one separately.  Use the most specific name you can "
            "read from visible labels."
        ),
        system_prompt=VLM_IDENTIFY_SYSTEM,
        model_name=model_name, temp=0.0, n_tokens=16384,
        disable_thinking=False,
    )
    if verbose:
        print(f"[VLM-identify-combined] Raw response ({len(response)} chars): "
              f"{response}")

    # Parse JSON array from response
    items = []
    # Find the first '[' and the matching ']'
    start = response.find("[")
    if start >= 0:
        depth = 0
        end = -1
        for i in range(start, len(response)):
            if response[i] == "[":
                depth += 1
            elif response[i] == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end >= 0:
            try:
                items = _json.loads(response[start:end])
            except Exception as e:
                if verbose:
                    print(f"[VLM-identify-combined] JSON parse error: {e}")
                items = []

        # ── Truncation recovery ──
        # If the closing ']' was never found, the response was truncated
        # mid-array (thinking models spend tokens on hidden reasoning).
        # Salvage all complete {...} entries from the partial array.
        if end < 0 and start >= 0:
            fragment = response[start:]
            if verbose:
                print(f"[VLM-identify-combined] Truncated array — "
                      f"attempting recovery from {len(fragment)} chars")
            # Extract all balanced {...} objects from the fragment
            recovered = []
            i = 0
            while i < len(fragment):
                if fragment[i] == "{":
                    obj_depth = 0
                    obj_end = -1
                    for j in range(i, len(fragment)):
                        if fragment[j] == "{":
                            obj_depth += 1
                        elif fragment[j] == "}":
                            obj_depth -= 1
                            if obj_depth == 0:
                                obj_end = j + 1
                                break
                    if obj_end > 0:
                        try:
                            obj = _json.loads(fragment[i:obj_end])
                            recovered.append(obj)
                        except Exception:
                            pass
                        i = obj_end
                    else:
                        break  # incomplete object — stop
                else:
                    i += 1
            if recovered:
                items = recovered
                if verbose:
                    print(f"[VLM-identify-combined] Recovered {len(recovered)} "
                          f"complete entries from truncated response")

    if not items and verbose:
        print("[VLM-identify-combined] Could not parse JSON array from response")

    # Validate entries and filter non-objects
    valid = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name or _is_non_object(name):
            continue
        try:
            row = int(entry["row"])
            col = int(entry["col"])
        except (KeyError, TypeError, ValueError):
            continue
        if row < 0 or col < 0:
            continue
        conf = str(entry.get("confidence", "medium")).lower()
        if conf not in ("high", "medium", "low"):
            conf = "medium"
        valid.append({"name": name, "row": row, "col": col, "confidence": conf})

    if verbose:
        print(f"[VLM-identify-combined] {len(valid)} objects after filtering "
              f"(from {len(items)} raw entries)")
    return valid


def _sam_segment(sam_model, rgb, px, py, verbose=True, label=""):
    """Run SAM3 at a single point.  Returns mask or None."""
    W, H = rgb.shape[1], rgb.shape[0]
    px, py = max(0, min(px, W - 1)), max(0, min(py, H - 1))
    try:
        results = sam_model.predict(source=rgb, points=[[px, py]], labels=[1], verbose=False)
        if results and results[0].masks is not None and len(results[0].masks.data) > 0:
            return results[0].masks.data[0].bool().cpu().numpy()
    except Exception as e:
        if verbose:
            print(f"[SAM3] Error for '{label}' at ({px}, {py}): {e}")
    return None


def perceive_scene(
    rgb: np.ndarray,
    molmo_processor, molmo_model, sam_model: SAM,
    vlm_model_name: str = "", verbose: bool = True,
) -> Tuple[np.ndarray, Dict[int, str], List[dict]]:
    """Full scene perception: VLM lists objects → point → SAM segments.

    When ``pointing_model=vlm``, uses a single combined VLM call that
    returns both object names and centre points — labels and coordinates
    are naturally tied (no separate per-label pointing).  For Molmo /
    RoboRefer backends, falls back to the legacy two-step flow.

    Non-object labels (table, floor, etc.) are filtered out automatically.
    """
    H, W = rgb.shape[:2]
    pil_image = Image.fromarray(rgb)

    detections = []

    if _pointing_backend == "vlm":
        # ── Combined call: labels + points + confidence in one VLM query ──
        items = _get_object_labels_and_points_from_vlm(
            rgb, model_name=vlm_model_name, verbose=verbose,
        )
        for item in items:
            row = max(0, min(1000, item["row"]))
            col = max(0, min(1000, item["col"]))
            y = int(round(row / 1000.0 * max(H - 1, 1)))
            x = int(round(col / 1000.0 * max(W - 1, 1)))
            detections.append({
                "label": item["name"],
                "x": x, "y": y,
                "confidence": item.get("confidence", "medium"),
            })
    else:
        # ── Legacy two-step: VLM labels → per-label pointing ──
        labels = _get_object_labels_from_vlm(rgb, model_name=vlm_model_name, verbose=verbose)
        if verbose:
            print(f"[VLM-identify] Found {len(labels)} objects: {labels}")
        if not labels:
            return rgb.copy(), {}, []

        # Filter non-object labels before pointing
        labels = [l for l in labels if not _is_non_object(l)]
        if verbose and len(labels) == 0:
            print("[VLM-identify] All labels filtered as non-objects.")

        backend_tag = _pointing_backend.capitalize()
        for label in labels:
            point_text = get_pointing_output(pil_image, molmo_processor, molmo_model, f"Point to the {label}.")
            if verbose:
                print(f"[{backend_tag}] '{label}' → {point_text[:200]}")
            pts = parse_pointing_output(point_text, image_size=(W, H))
            if pts:
                det = pts[0]
                det["label"] = label
                detections.append(det)
            elif verbose:
                print(f"[{backend_tag}] Could not find point for '{label}', skipping.")

    if not detections:
        return rgb.copy(), {}, []

    valid = []
    masks = []
    for det in detections:
        mask = _sam_segment(sam_model, rgb, det["x"], det["y"], verbose, det["label"])
        if mask is None:
            continue

        # Deduplicate: if IoU > 0.7 with an existing mask, keep the one
        # with the larger area (more reliable segment).  See §3.
        dup_idx = None
        mask_area = int(mask.sum())
        for j, existing_mask in enumerate(masks):
            inter = np.logical_and(mask, existing_mask).sum()
            union = np.logical_or(mask, existing_mask).sum()
            if union > 0 and inter / union > 0.7:
                dup_idx = j
                break
        if dup_idx is not None:
            existing_area = int(masks[dup_idx].sum())
            if mask_area > existing_area:
                # Replace with the larger mask (better segment)
                masks[dup_idx] = mask
                valid[dup_idx]["mask"] = mask
                valid[dup_idx]["label"] = det["label"]
            # Either way, skip adding a new entry
            continue

        det["mask"] = mask
        masks.append(mask)
        valid.append(det)

    if not valid:
        return rgb.copy(), {}, []

    marker_map = {i: d["label"] for i, d in enumerate(valid, 1)}
    labelled = _create_labelled_overlay(rgb, masks, list(marker_map.keys()), marker_map)
    return labelled, marker_map, valid


def perceive_find_object(
    rgb: np.ndarray, target_name: str,
    molmo_processor, molmo_model, sam_model: SAM,
    verbose: bool = True, target_display_name: str = None,
) -> Tuple[np.ndarray, Dict[int, str], List[dict], str]:
    """Locate ALL visible instances of a named object.

    Returns (labelled_img, marker_map, detections, status) where marker_map
    is {1: display, 2: display, ...} — one entry per detected instance.
    Status is "found" if >=1 instance was detected, else "not_visible".
    Masks with IoU > 0.7 are deduplicated.
    """
    if not target_name and not target_display_name:
        return rgb.copy(), {}, [], "no_target"
    H, W = rgb.shape[:2]
    pil_image = Image.fromarray(rgb)
    display = target_display_name or target_name.replace("_", " ")

    point_text = get_pointing_output(pil_image, molmo_processor, molmo_model, f"Point to the {display}.")
    if verbose:
        print(f"[FindObject] {_pointing_backend} for '{display}': {point_text[:300]}")
    pts = parse_pointing_output(point_text, image_size=(W, H))
    if not pts:
        return rgb.copy(), {}, [], "not_visible"

    # Segment ALL returned points (multi-instance)
    valid = []
    masks = []
    for pt in pts:
        pt["label"] = display
        mask = _sam_segment(sam_model, rgb, pt["x"], pt["y"], verbose, display)
        if mask is None:
            continue
        # Deduplicate: skip if IoU > 0.7 with any existing mask
        dup = False
        for existing_mask in masks:
            inter = np.logical_and(mask, existing_mask).sum()
            union = np.logical_or(mask, existing_mask).sum()
            if union > 0 and inter / union > 0.7:
                dup = True
                break
        if dup:
            continue
        pt["mask"] = mask
        masks.append(mask)
        valid.append(pt)

    if not valid:
        return rgb.copy(), {}, [], "not_visible"

    marker_map = {i: display for i in range(1, len(valid) + 1)}
    labelled = _create_labelled_overlay(rgb, masks, list(marker_map.keys()), marker_map)
    return labelled, marker_map, valid, "found"


def perceive_get_obstructors(
    rgb: np.ndarray, target_name: str, vlm_model_name: str,
    molmo_processor, molmo_model, sam_model: SAM,
    verbose: bool = True, target_display_name: str = None,
) -> Tuple[np.ndarray, Dict[int, str], List[dict]]:
    """Identify and segment objects blocking the target."""
    if not target_name and not target_display_name:
        return rgb.copy(), {}, []
    H, W = rgb.shape[:2]
    pil_image = Image.fromarray(rgb)
    display = target_display_name or target_name.replace("_", " ")

    prompt = (
        f"The target object '{display}' is NOT directly visible in this scene — "
        f"it is buried under or surrounded by other objects. "
        f"List the objects that are most likely on top of or directly blocking the "
        f"'{display}'. These are the objects the robot should remove first."
    )
    response = call_model(
        images=[rgb], prompt=prompt, system_prompt=VLM_OBSTRUCT_SYSTEM,
        model_name=vlm_model_name, temp=0.0, n_tokens=4096,
        disable_thinking=False,  # reasoning on — better obstruction analysis
    )
    if verbose:
        print(f"[GetObstructors] VLM identified blockers: {response.strip()}")
    labels = [l.strip() for l in response.split(",") if l.strip()]
    if not labels:
        return rgb.copy(), {}, []

    detections = []
    backend_tag = _pointing_backend.capitalize()
    for label in labels:
        point_text = get_pointing_output(pil_image, molmo_processor, molmo_model, f"Point to the {label}.")
        pts = parse_pointing_output(point_text, image_size=(W, H))
        if pts:
            det = pts[0]
            det["label"] = label
            detections.append(det)
        elif verbose:
            print(f"[GetObstructors] {backend_tag} could not point to '{label}', skipping.")
    if not detections:
        return rgb.copy(), {}, []

    valid = []
    masks = []
    for det in detections:
        mask = _sam_segment(sam_model, rgb, det["x"], det["y"], verbose, det["label"])
        if mask is not None:
            det["mask"] = mask
            masks.append(mask)
            valid.append(det)
    if not valid:
        return rgb.copy(), {}, []

    marker_map = {i: d["label"] for i, d in enumerate(valid, 1)}
    labelled = _create_labelled_overlay(rgb, masks, list(marker_map.keys()), marker_map)
    return labelled, marker_map, valid


# ---------------------------------------------------------------------------
# Overlay / marker drawing
# ---------------------------------------------------------------------------


def draw_pointing_debug(
    rgb: np.ndarray,
    detections: List[dict],
    marker_map: Dict[int, str] = None,
) -> np.ndarray:
    """Draw pointing-model output on a copy of the RGB image.

    Each detection's (x, y) pixel coordinate is drawn as a coloured circle
    with its marker ID and label.  Useful for debugging what RoboRefer/Molmo
    actually pointed to before SAM segmentation.

    Returns a new image (does not modify *rgb* in place).
    """
    img = np.ascontiguousarray(rgb.copy())
    H, W = img.shape[:2]
    radius = max(5, min(H, W) // 80)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.35, min(H, W) / 1200)
    thickness = 1

    # Colour palette (cycle if > 10 detections)
    palette = [
        (255, 0, 0), (0, 200, 0), (0, 80, 255), (255, 200, 0),
        (200, 0, 200), (0, 200, 200), (255, 100, 0), (100, 255, 0),
        (0, 100, 255), (200, 200, 0),
    ]

    for i, det in enumerate(detections):
        px, py = int(det["x"]), int(det["y"])
        colour = palette[i % len(palette)]
        mid = i + 1  # marker IDs are 1-based
        label = det.get("label", "")
        if marker_map:
            label = marker_map.get(mid, label)

        # Filled + outline circle
        cv2.circle(img, (px, py), radius, colour, -1)
        cv2.circle(img, (px, py), radius, (0, 0, 0), 1)

        # Label text
        text = f"{mid}: {label}" if label else str(mid)
        tx, ty = px + radius + 3, py + 4
        # Background rectangle for readability
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(img, (tx - 1, ty - th - 2), (tx + tw + 1, ty + 3),
                      (0, 0, 0), -1)
        cv2.putText(img, text, (tx, ty), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    return img


def _create_labelled_overlay(
    rgb: np.ndarray, masks: List[np.ndarray],
    labels: List[int], marker_map: Dict[int, str],
) -> np.ndarray:
    """Create a numbered segmentation overlay on the RGB image.

    The mask is rendered with ~60% opacity (clearly tinted) and a thick
    contour (4 px) so viewers can see exactly which pixels belong to each
    object.  Labels are drawn at the mask centroid with a dark pill
    background so they remain legible against any background colour.
    """
    labelled = rgb.copy().astype(np.float32)
    np.random.seed(42)
    # Use saturated colours (hue-spread rather than pure random) so each mask
    # is visually distinct.  We generate a palette in HSV and convert to BGR.
    hsv_palette = np.zeros((max(len(masks), 1), 1, 3), dtype=np.uint8)
    for i in range(len(masks)):
        hsv_palette[i, 0] = [int(180 * i / max(len(masks), 1)), 220, 230]
    bgr_palette = cv2.cvtColor(hsv_palette, cv2.COLOR_HSV2BGR).reshape(-1, 3)
    # Input rgb is in RGB; swap to match
    palette = bgr_palette[:, ::-1]  # BGR → RGB for blending with `rgb`

    # Alpha-blend each mask separately so overlapping regions still show both
    # colours blended with the underlying image.
    ALPHA = 0.55
    for i, mask in enumerate(masks):
        colour = np.array(palette[i], dtype=np.float32)
        m3 = mask[..., None].astype(np.float32) * ALPHA
        labelled = labelled * (1.0 - m3) + colour * m3

    labelled = np.clip(labelled, 0, 255).astype(np.uint8)

    # Thick contours in a slightly darker shade for crisp boundaries.
    for i, mask in enumerate(masks):
        colour = tuple(int(c * 0.6) for c in palette[i])   # darker outline
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(labelled, contours, -1, colour, 4, cv2.LINE_AA)

    # Labels on top (drawn last so they are never occluded by contours).
    for i, mask in enumerate(masks):
        M = cv2.moments(mask.astype(np.uint8) * 255)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        else:
            ys, xs = np.where(mask)
            cx, cy = int(xs.mean()), int(ys.mean())
        text = str(labels[i])
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), bl = cv2.getTextSize(text, font, 0.9, 2)
        pad = 6
        # Dark pill background
        cv2.rectangle(labelled,
                      (cx - tw // 2 - pad, cy - th // 2 - pad),
                      (cx + tw // 2 + pad, cy + th // 2 + pad + bl),
                      (0, 0, 0), -1)
        # Light border for contrast
        cv2.rectangle(labelled,
                      (cx - tw // 2 - pad, cy - th // 2 - pad),
                      (cx + tw // 2 + pad, cy + th // 2 + pad + bl),
                      (255, 255, 255), 1)
        cv2.putText(labelled, text, (cx - tw // 2, cy + th // 2),
                    font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return labelled


def compute_ab_marker_info(
    seg: np.ndarray,
    marker_obj_ids: Dict[str, int],
    marker_full_area: Dict[str, int],
    visibility_threshold: float = 0.30,
) -> Dict[str, Dict]:
    """Compute visibility + normalized [0, 1000] centroid for A/B target objects.

    The image is kept clean — we do NOT draw markers on it.  The resulting
    info is provided to the VLM as a text block (see ``format_ab_targets_block``).

    Called fresh every turn of the agentic loop, so a point that was
    blank when the object was occluded automatically reappears once
    obstructors are cleared and the visible fraction crosses the
    ``visibility_threshold`` again.

    Args:
        seg:                PyBullet segmentation buffer (same resolution as RGB).
        marker_obj_ids:     ``{"A": obj_id, "B": obj_id}``.
        marker_full_area:   ``{"A": full_pixels, "B": full_pixels}`` — the
                            unoccluded mask area for each object, captured at
                            spawn time.
        visibility_threshold: Fraction of ``full_area`` that must be visible
                            for the object to be considered identifiable.

    Returns:
        ``{"A": {"visible": bool, "point": [row, col] or None,
                "visibility": float (0–1)},
           "B": ...}``
        ``point`` is normalized to a [0, 1000] grid (row=0 top, col=0 left),
        or ``None`` if the object is below the visibility threshold.
        ``visibility`` is retained in the returned dict for programmatic
        callers (logs, tests) but is deliberately NOT exposed to the VLM
        by ``format_ab_targets_block``.
    """
    H, W = seg.shape[:2]
    out: Dict[str, Dict] = {}
    for letter in ("A", "B"):
        oid = marker_obj_ids.get(letter) if marker_obj_ids else None
        full_area = (marker_full_area or {}).get(letter, 0)
        if oid is None or full_area <= 0:
            out[letter] = {"visible": False, "point": None, "visibility": 0.0}
            continue
        vis_mask = (seg == oid)
        vis_px = int(vis_mask.sum())
        ratio = vis_px / float(full_area)
        if ratio < visibility_threshold or vis_px == 0:
            out[letter] = {"visible": False, "point": None, "visibility": float(ratio)}
            continue
        ys, xs = np.where(vis_mask)
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        # Snap centroid to the nearest visible pixel — the mean of a
        # non-convex visible region (e.g. L-shaped) can fall in the
        # occluded gap, which would give the VLM a point on the
        # occluder rather than on the target object.
        cy_px, cx_px = int(round(cy)), int(round(cx))
        if (cy_px < 0 or cy_px >= H or cx_px < 0 or cx_px >= W
                or not vis_mask[cy_px, cx_px]):
            # Mean centroid is NOT on the visible mask — find the
            # closest visible pixel via squared-distance.
            dists = (ys - cy) ** 2 + (xs - cx) ** 2
            nearest_idx = np.argmin(dists)
            cy, cx = float(ys[nearest_idx]), float(xs[nearest_idx])
        row = int(round(cy / max(H - 1, 1) * 1000))
        col = int(round(cx / max(W - 1, 1) * 1000))
        row = max(0, min(1000, row))
        col = max(0, min(1000, col))
        out[letter] = {"visible": True, "point": [row, col],
                        "visibility": float(ratio)}
    return out


def format_ab_targets_block(ab_info: Dict[str, Dict]) -> str:
    """Render A/B target info as a text block for the user prompt.

    Each object gets a single line with its normalized ``[row, col]``
    centroid on the [0, 1000] grid.  If the object is below the
    visibility threshold, its point is left blank — the block is
    recomputed every turn, so the point reappears once the object
    becomes visible again (e.g. after removing an obstructor).

    Includes the section header — callers should only invoke this for
    same_attribute / relative_size questions.  Non-A/B questions pass
    an empty string so the entire section is omitted.
    """
    if not ab_info:
        return ""
    lines = [
        "== A/B TARGETS ==",
        "(Each entry gives a normalized [row, col] centroid on a [0, 1000] grid;",
        "row=0 top, col=0 left. A blank point means the object is severely",
        "cluttered/occluded — clear obstructors and the point will reappear.)",
    ]
    for letter in ("A", "B"):
        info = ab_info.get(letter)
        if info is None:
            lines.append(f"  {letter}: (undefined)")
            continue
        if info.get("visible") and info.get("point") is not None:
            r, c = info["point"]
            lines.append(f"  {letter}: point=[{r}, {c}]")
        else:
            lines.append(f"  {letter}: point=[ ,  ]")
    return "\n".join(lines)


def draw_ab_markers(
    rgb: np.ndarray, seg: np.ndarray,
    marker_obj_ids: Dict[str, int],
    marker_full_area: Dict[str, int],
    visibility_threshold: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, bool]]:
    """Draw A/B letter markers on objects if they are ≥ ``visibility_threshold`` visible.

    NOTE: as of Issue #1 (FIXES_FOR_April16.MD), markers are NO LONGER drawn
    on images shown to the VLM.  A/B identity is communicated in text via
    ``format_ab_targets_block()``.  This function is retained only for
    debug / GT-annotation images that humans inspect (e.g. ``*_gt_scene.png``).

    Returns (annotated_rgb, {"A": bool, "B": bool}).
    """
    annotated = np.ascontiguousarray(rgb.copy())
    h, w = seg.shape[:2]
    markers_visible: Dict[str, bool] = {}
    colors = {"A": (255, 50, 50), "B": (50, 50, 255)}

    for letter in ("A", "B"):
        oid = marker_obj_ids.get(letter)
        full_area = marker_full_area.get(letter, 0)
        if oid is None or full_area <= 0:
            markers_visible[letter] = False
            continue
        vis_mask = (seg == oid)
        ratio = int(vis_mask.sum()) / float(full_area)
        if ratio < visibility_threshold:
            markers_visible[letter] = False
            continue
        markers_visible[letter] = True
        ys, xs = np.where(vis_mask)
        cy, cx = int(ys.mean()), int(xs.mean())
        color = colors[letter]
        radius = max(14, min(h, w) // 30)
        cv2.circle(annotated, (cx, cy), radius, (0,0,0), -1)
        cv2.circle(annotated, (cx, cy), radius, color, 2)
        fs = radius / 20.0
        tsz = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)[0]
        cv2.putText(annotated, letter,
                    (cx - tsz[0]//2, cy + tsz[1]//2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), 2, cv2.LINE_AA)
    return annotated, markers_visible


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def load_prompt(filename: str) -> str:
    """Load a prompt template from ``prompts/vlm_demo/``."""
    path = os.path.join(PROMPT_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def format_marker_mapping(marker_map: Dict[int, str]) -> str:
    """Format marker_map as a numbered list for the prompt."""
    if not marker_map:
        return "(no objects detected)"
    return "\n".join(f"  [{n}] {marker_map[n]}" for n in sorted(marker_map.keys()))


def format_action_history(history: List[dict]) -> str:
    """Build a detailed action-history string for the prompt."""
    if not history:
        return "(no actions taken yet)"
    lines = []
    for i, entry in enumerate(history, 1):
        tool = entry.get("tool", "unknown")
        reasoning = entry.get("belief", "")
        if tool == "survey_scene":
            n = entry.get("n_objects_detected", 0)
            mm = entry.get("marker_map", {})
            obj_list = ", ".join(f"[{k}] {v}" for k, v in sorted(mm.items(), key=lambda x: x[0]))
            lines.append(f"  Step {i}: perceive_scene → {n} objects: {obj_list}")
        elif tool == "locate_object":
            oname = entry.get("object_name", "?")
            status = entry.get("status", "?")
            if status == "found":
                lines.append(f"  Step {i}: perceive_find_object('{oname}') → found")
            elif status == "scene_scan":
                n = entry.get("n_objects_detected", 0)
                note = entry.get("note", "")
                lines.append(f"  Step {i}: perceive_find_object → scene scan ({n} objects). {note}")
            else:
                lines.append(f"  Step {i}: perceive_find_object('{oname}') → NOT VISIBLE")
        elif tool == "perceive_get_obstructors":
            obs = entry.get("obstructors", [])
            mm = entry.get("marker_map", {})
            obj_list = ", ".join(f"[{k}] {v}" for k, v in sorted(mm.items(), key=lambda x: x[0]))
            lines.append(f"  Step {i}: perceive_get_obstructors → {len(obs)} obstructors: {obj_list}")
        elif tool == "grasp":
            oid = entry.get("object_id", "?")
            oname = entry.get("object_name", "?")
            ok = entry.get("success", False)
            note = entry.get("note", "")
            if ok:
                lines.append(f"  Step {i}: grasp(#{oid} '{oname}') → REMOVED ✓")
            else:
                lines.append(f"  Step {i}: grasp(#{oid} '{oname}') → FAILED ✗ {note}")
        elif tool == "push":
            oid = entry.get("object_id", "?")
            oname = entry.get("object_name", "?")
            direction = entry.get("direction", "?")
            ok = entry.get("success", False)
            note = entry.get("note", "")
            if ok:
                lines.append(f"  Step {i}: push(#{oid} '{oname}', {direction}) → PUSHED ✓")
            else:
                lines.append(f"  Step {i}: push(#{oid} '{oname}', {direction}) → FAILED ✗ {note}")
        elif tool == "answer_question":
            ans = entry.get("answer", "?")
            lines.append(f"  Step {i}: answer_question → \"{ans}\"")
        elif tool == "error":
            note = entry.get("note", "parse error")
            lines.append(f"  Step {i}: ERROR — {note[:150]}")
        else:
            lines.append(f"  Step {i}: {tool}")
        if reasoning:
            lines.append(f"           Reasoning: {reasoning}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Non-object label filter
# ---------------------------------------------------------------------------

FILTER_OUT_LABELS = {
    "table", "floor", "wooden floor", "wood floor", "ground", "background",
    "wall", "tray", "basket", "shadow", "surface", "patterned floor",
    "brown table", "wooden table",
}


def _is_non_object(label: str) -> bool:
    """Return True if the label is a non-object (table, floor, etc.).

    Uses substring matching so compound variants like "wooden surface",
    "brown table", "table surface" are caught without enumerating every
    possible combination.  See FIXES_FOR_April16.MD §9.
    """
    lbl = label.strip().lower()
    if lbl in FILTER_OUT_LABELS:
        return True
    return any(filt in lbl for filt in FILTER_OUT_LABELS)


def _filter_non_objects(detections: List[dict], marker_map: Dict[int, str]):
    """Remove non-object detections and re-index markers 1..N.

    Returns (filtered_detections, new_marker_map).
    """
    kept = [(d, label) for d, (_, label) in zip(detections, sorted(marker_map.items()))
            if not _is_non_object(label)]
    if not kept:
        return [], {}
    new_dets = [d for d, _ in kept]
    new_map = {i: label for i, (_, label) in enumerate(kept, 1)}
    return new_dets, new_map


# ---------------------------------------------------------------------------
# Centroid / quadrant helpers
# ---------------------------------------------------------------------------

def compute_centroid_rowcol(mask: np.ndarray, image_hw: Tuple[int, int] = None) -> Tuple[int, int]:
    """Compute centroid of a binary mask, normalized to [0, 1000] row/col grid."""
    ys, xs = np.where(mask.astype(bool))
    if len(ys) == 0:
        return (500, 500)
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    H, W = mask.shape[:2] if image_hw is None else image_hw
    row = int(round(cy / max(H - 1, 1) * 1000))
    col = int(round(cx / max(W - 1, 1) * 1000))
    return (max(0, min(1000, row)), max(0, min(1000, col)))


def compute_quadrant(row: int, col: int) -> str:
    """Return quadrant name on [0, 1000] grid."""
    # Center band: 333-666 for both row and col
    if 333 <= row <= 666 and 333 <= col <= 666:
        return "center"
    v = "top" if row < 500 else "bottom"
    h = "left" if col < 500 else "right"
    return f"{v}-{h}"


def _compute_visibility(mask: np.ndarray) -> float:
    """Estimate visibility from mask area (1.0 = fully visible placeholder).

    True visibility would need GT full-area data which is unavailable at runtime.
    We return 1.0 as a placeholder — the VLM should judge from the image.
    """
    return 1.0


# ---------------------------------------------------------------------------
# Perception meta builder
# ---------------------------------------------------------------------------

def build_perception_meta(
    perception_type: str,
    marker_map: Dict[int, str],
    detections: List[dict],
    image_hw: Tuple[int, int],
    query: str = None,
    status: str = "found",
) -> dict:
    """Build a perception_meta dict from perception results.

    Contains marker_map, centroids, visibilities, image_hw and a labelled_img
    slot (set by caller).
    """
    centroids = {}
    visibilities = {}
    mask_areas = {}
    confidences = {}
    for i, det in enumerate(detections, 1):
        mask = det.get("mask")
        if mask is not None:
            centroids[i] = compute_centroid_rowcol(mask, image_hw)
            visibilities[i] = _compute_visibility(mask)
            mask_areas[i] = int(mask.astype(bool).sum())
        else:
            print("Masks were not detected. PLEASE CHECK")
            centroids[i] = (500, 500)
            visibilities[i] = 1.0
            mask_areas[i] = 0
        confidences[i] = det.get("confidence", "medium")
    return {
        "type": perception_type,
        "marker_map": dict(marker_map),
        "centroids": centroids,
        "visibilities": visibilities,
        "mask_areas": mask_areas,
        "confidences": confidences,
        "image_hw": image_hw,
        "query": query,
        "status": status,
        "fresh": True,
        "labelled_img": None,  # set by caller
    }


# ---------------------------------------------------------------------------
# New prompt formatters (§5.3 – §5.7)
# ---------------------------------------------------------------------------

def format_perception_yaml(
    perception_meta: dict,
) -> str:
    """Return the YAML-style text block for the latest perception result."""
    if perception_meta is None:
        return ("(no perception run yet — call survey_scene or "
                "locate_object before grasping/pushing)")

    ptype = perception_meta["type"]
    mm = perception_meta["marker_map"]
    centroids = perception_meta["centroids"]
    vis = perception_meta["visibilities"]
    mask_areas = perception_meta.get("mask_areas", {})
    hw = perception_meta["image_hw"]
    total_pixels = max(hw[0] * hw[1], 1)
    query = perception_meta.get("query")
    status = perception_meta.get("status", "found")

    lines = []
    lines.append(f"perception_type: {ptype}")

    if ptype == "find_object":
        lines.append(f'query: "{query}"')
        lines.append(f"status: {status}")
        if status == "not_found":
            lines.append("note: Requested object not detected in current view. "
                         "It may be hidden, occluded, or not present. "
                         "Consider survey_scene to get a full inventory.")
            return "\n".join(lines)
        lines.append(f"n_instances: {len(mm)}")

    lines.append(f"image_hw: [{hw[0]}, {hw[1]}]")
    if ptype == "scene":
        lines.append(f"n_objects: {len(mm)}")
    lines.append("objects:")

    confidences = perception_meta.get("confidences", {})

    for mid in sorted(mm.keys()):
        name = mm[mid]
        rc = centroids.get(mid, (500, 500))
        v = vis.get(mid, 1.0)
        area_px = mask_areas.get(mid, 0)
        area_pct = area_px / total_pixels * 100.0 if area_px else 0.0
        q = compute_quadrant(rc[0], rc[1])
        conf = confidences.get(mid, "medium")
        area_str = f"  area: {area_pct:.1f}%"
        conf_str = f"  confidence: {conf}" if conf != "medium" else ""
        vis_str = f"  visibility: {v:.1f}" if v < 0.9 else ""
        occ_note = "  (partially occluded)" if v < 0.7 else ""
        lines.append(
            f'  - id: {mid}   name: "{name}"   '
            f'centroid_rowcol: [{rc[0]}, {rc[1]}]  '
            f'quadrant: "{q}"{area_str}{conf_str}{vis_str}{occ_note}'
        )

    lines.append("note: IDs are valid until the next grasp or push "
                  "— after any manipulation, re-run perception before using an ID.")
    lines.append("note: 'area' is the % of total image pixels occupied by the object's visible mask — "
                  "use it as a rough proxy for apparent size (larger area ≈ larger or closer object).")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mental map — persistent perception aggregate (FIXES_FOR_April18 P2-3)
# ---------------------------------------------------------------------------
#
# The mental map aggregates all perception calls since the last
# manipulation.  A ``perceive_find_object`` no longer wipes a prior
# ``perceive_scene`` — the two results merge.  Entries are deduplicated
# by the *PyBullet object ID* under the centroid pixel (looked up in the
# atomic-seg frame captured alongside the Blender RGB), so two detections
# pointing to the same physical body are coalesced.  This is used
# internally for dedup only — the VLM sees perception labels, never
# PyBullet IDs.
#
# The map is cleared on every manipulation (grasp / push).
#
# Each entry value is:
#   {
#     "name":          str,               # display label from perception
#     "centroid_rowcol": (row, col),     # latest seen
#     "quadrant":      str,
#     "area_pct":      float,             # most-recent visible area %
#     "visibility":    float,             # 0..1
#     "source_tool":   str,               # which tool first detected it
#     "first_step":    int,               # step when first seen
#     "last_step":     int,               # step when last refreshed
#   }

def mental_map_new() -> dict:
    """Return a fresh (empty) mental map."""
    return {}


def _lookup_pyb_id(seg: np.ndarray, row: int, col: int, radius: int = 5) -> int:
    """Return the PyBullet object ID at (row, col) in the seg buffer, or -1.

    Uses a small neighbourhood (``radius`` px) and takes the majority-vote
    non-zero ID — robust to the centroid landing on a mask boundary.
    """
    if seg is None:
        return -1
    H, W = seg.shape[:2]
    r0, r1 = max(0, row - radius), min(H, row + radius + 1)
    c0, c1 = max(0, col - radius), min(W, col + radius + 1)
    patch = seg[r0:r1, c0:c1]
    if patch.size == 0:
        return -1
    vals, counts = np.unique(patch[patch > 0], return_counts=True)
    if len(vals) == 0:
        return -1
    return int(vals[int(np.argmax(counts))])


def mental_map_add(
    mental_map: dict,
    perception_meta: dict,
    seg_pb: np.ndarray,
    source_tool: str,
    step: int,
) -> dict:
    """Merge a fresh perception_meta into the mental map.

    Dedup key is the PyBullet object ID under each detection's centroid.
    When the key already exists we refresh centroid/area/visibility and
    bump ``last_step``; ``first_step`` / ``source_tool`` are preserved
    from the earliest observation.  Returns ``mental_map`` (mutated).
    """
    if perception_meta is None:
        return mental_map
    mm_labels = perception_meta.get("marker_map", {})
    centroids = perception_meta.get("centroids", {})
    vis = perception_meta.get("visibilities", {})
    mask_areas = perception_meta.get("mask_areas", {})
    hw = perception_meta.get("image_hw", (1, 1))
    total_pixels = max(hw[0] * hw[1], 1)

    for mid, name in mm_labels.items():
        rc = centroids.get(mid, (500, 500))
        area_px = mask_areas.get(mid, 0)
        v = vis.get(mid, 1.0)
        area_pct = area_px / total_pixels * 100.0 if area_px else 0.0
        q = compute_quadrant(rc[0], rc[1])

        # Map normalized centroid (0-1000) back to pixel row/col for seg
        # lookup.  ``centroids`` is in the 0-1000 grid (see
        # ``compute_centroid_rowcol``).
        H, W = hw
        px_row = int(round(rc[0] / 1000.0 * max(H - 1, 1)))
        px_col = int(round(rc[1] / 1000.0 * max(W - 1, 1)))
        pyb_id = _lookup_pyb_id(seg_pb, px_row, px_col)

        # If the seg lookup fails (point on table / air), fall back to a
        # pixel-distance key so at least within-turn duplicates collapse.
        key = pyb_id if pyb_id > 0 else f"px_{px_row}_{px_col}"

        if key in mental_map:
            entry = mental_map[key]
            entry["centroid_rowcol"] = rc
            entry["quadrant"] = q
            entry["area_pct"] = area_pct
            entry["visibility"] = v
            entry["last_step"] = step
            # Keep the name that looks *less* generic (prefer the one with
            # more attribute words — crude heuristic).
            if len(str(name).split()) > len(str(entry["name"]).split()):
                entry["name"] = name
        else:
            mental_map[key] = {
                "name": name,
                "centroid_rowcol": rc,
                "quadrant": q,
                "area_pct": area_pct,
                "visibility": v,
                "source_tool": source_tool,
                "first_step": step,
                "last_step": step,
            }

    return mental_map


def format_mental_map(
    mental_map: dict,
    current_step: int,
    latest_perception_meta: dict = None,
) -> str:
    """Format the mental map as a prompt block.

    If ``latest_perception_meta`` is supplied and is fresh, it is rendered
    as the "most recent perception" block (same text as
    ``format_perception_yaml``) and the mental map is rendered under a
    separate "mental_map" section showing all *other* still-known
    entries with their age (turns since last seen).
    """
    out_lines: list = []

    latest_fresh = (latest_perception_meta is not None
                    and latest_perception_meta.get("fresh", False))
    if latest_fresh:
        out_lines.append("# Most-recent perception result")
        out_lines.append(format_perception_yaml(latest_perception_meta))

    if not mental_map:
        if not latest_fresh:
            return ("(no perception run yet — call perceive_scene or "
                    "perceive_find_object before grasping/pushing)")
        return "\n".join(out_lines)

    # Only show mental_map entries NOT already in the latest perception —
    # the latest perception result (above) already has IDs, centroids,
    # area%, confidence for everything it detected.  The mental map is
    # only useful for objects seen in earlier scans but not the latest.
    latest_names = set()
    if latest_fresh and latest_perception_meta:
        latest_names = set(
            str(v).lower()
            for v in latest_perception_meta.get("marker_map", {}).values()
        )

    entries = sorted(mental_map.items(),
                      key=lambda kv: (kv[1]["first_step"], kv[1]["name"]))
    extra_entries = [
        (_key, e) for _key, e in entries
        if e["name"].lower() not in latest_names
    ]

    if extra_entries:
        out_lines.append("")
        out_lines.append("# additional objects from earlier perceptions "
                         "(not in the latest scan)")
        out_lines.append(f"n_entries: {len(extra_entries)}")
        out_lines.append("entries:")
        for _key, e in extra_entries:
            area_str = f"  area: {e['area_pct']:.1f}%"
            vis_str = f"  visibility: {e['visibility']:.1f}" \
                if e["visibility"] < 0.9 else ""
            out_lines.append(
                f'  - name: "{e["name"]}"   '
                f'centroid_rowcol: [{e["centroid_rowcol"][0]}, {e["centroid_rowcol"][1]}]  '
                f'quadrant: "{e["quadrant"]}"{area_str}{vis_str}  '
                f'source: {e["source_tool"]}  first_seen: step {e["first_step"]}'
            )
        out_lines.append("note: These objects were seen in earlier perceptions "
                         "but not detected in the latest scan. They may have "
                         "moved or been removed.")
    return "\n".join(out_lines)


def format_scene_state(
    q_desc: dict,
    objects_removed: list,
    latest_perception_meta: dict = None,
    history: list = None,
) -> str:
    """Return the SCENE STATE block (§5.3).

    Note: A/B marker visibility is intentionally NOT included here.
    The VLM must infer marker visibility from the RGB image itself.
    """
    qtype = q_desc.get("question_type", "")
    question = q_desc.get("question", "")

    # Derive goal from question type
    if qtype == "under_object":
        cover = q_desc.get("cover_object", "the cover object")
        goal = f"identify the object hidden under the {cover}."
    elif qtype == "counting":
        goal = f"count the target objects in the scene."
    elif qtype == "interactive_counting":
        goal = f"remove objects then count how many remain."
    elif qtype == "existence":
        goal = f"determine whether the queried object is present."
    elif qtype == "same_attribute":
        goal = f"compare the color of objects marked A and B."
    elif qtype == "relative_size":
        goal = f"compare volumes of objects marked A and B."
    else:
        goal = f"answer: {question[:80]}"

    lines = [f"Goal: {goal}", ""]

    # Object inventory is provided by the PERCEPTION RESULT section
    # (with IDs, centroids, area%, confidence).  We don't duplicate it
    # here to avoid cognitive dilution.
    n_known = 0
    if latest_perception_meta and latest_perception_meta.get("marker_map"):
        n_known = len(latest_perception_meta["marker_map"])
    if n_known:
        lines.append(f"Objects perceived: {n_known} (see PERCEPTION RESULT for details)")
    else:
        lines.append("Objects perceived: none yet — run survey_scene or locate_object")

    lines.append("")

    # Removed objects
    if objects_removed:
        lines.append("Removed:")
        for name, step_removed in objects_removed:
            lines.append(f"  - {name}  (step {step_removed})")
    else:
        lines.append("Removed: (none)")

    lines.append("")

    # Attempts summary
    if history:
        from collections import Counter
        tool_counts = Counter()
        grasp_results = {}  # name → {ok, fail}
        for entry in history:
            t = entry.get("tool", "?")
            if t == "locate_object":
                oname = entry.get("object_name", "?")
                tool_counts[f"perceive_find_object('{oname}')"] += 1
            elif t == "survey_scene":
                tool_counts["survey_scene"] += 1
            elif t == "grasp":
                oname = entry.get("object_name", "?")
                if oname not in grasp_results:
                    grasp_results[oname] = {"ok": 0, "fail": 0}
                if entry.get("success"):
                    grasp_results[oname]["ok"] += 1
                else:
                    grasp_results[oname]["fail"] += 1
            elif t == "push":
                oname = entry.get("object_name", "?")
                direction = entry.get("direction", "?")
                ok = "✓" if entry.get("success") else "✗"
                tool_counts[f"push({oname}, {direction}) {ok}"] += 1

        lines.append("Attempts summary:")
        for k, v in tool_counts.items():
            lines.append(f"  - {k}: {v} call(s)")
        for name, r in grasp_results.items():
            lines.append(f"  - grasp {name}: {r['fail']} failed, {r['ok']} succeeded")
    else:
        lines.append("Attempts summary: (none)")

    lines.append("")

    return "\n".join(lines)


def format_agent_notes(last_plan: str, last_belief: str) -> str:
    """Return the YOUR NOTES FROM LAST TURN block (§5.5)."""
    if not last_plan and not last_belief:
        return "(no prior notes — this is your first turn; output a plan)"
    parts = []
    if last_plan:
        parts.append(f"Plan:   {last_plan}")
    if last_belief:
        parts.append(f"Belief: {last_belief}")
    return "\n".join(parts)


def format_recent_actions(history: list, n: int = 2) -> str:
    """Return last N actions verbatim with reasoning (§5.6)."""
    if not history:
        return "(no actions taken yet)"
    recent = history[-n:]
    lines = []
    for entry in recent:
        step = entry.get("step_number", "?")
        tool = entry.get("tool", "?")
        reasoning = entry.get("belief", "")

        if tool == "survey_scene":
            n_obj = entry.get("n_objects_detected", 0)
            lines.append(f"  Step {step}: perceive_scene → {n_obj} objects")
        elif tool == "locate_object":
            oname = entry.get("object_name", "?")
            status = entry.get("status", "?")
            n_inst = entry.get("n_instances", 0)
            if status == "found":
                lines.append(f"  Step {step}: perceive_find_object('{oname}') → {n_inst} instance(s)")
            else:
                lines.append(f"  Step {step}: perceive_find_object('{oname}') → NOT FOUND")
        elif tool == "grasp":
            oid = entry.get("object_id", "?")
            oname = entry.get("object_name", "?")
            ok = entry.get("success", False)
            if ok:
                lines.append(f"  Step {step}: grasp_and_remove(#{oid} '{oname}') → REMOVED ✓")
            else:
                lines.append(f"  Step {step}: grasp_and_remove(#{oid} '{oname}') → FAILED ✗")
        elif tool == "push":
            oid = entry.get("object_id", "?")
            oname = entry.get("object_name", "?")
            d = entry.get("direction", "?")
            ok = entry.get("success", False)
            tag = "PUSHED ✓" if ok else "FAILED ✗"
            lines.append(f"  Step {step}: push(#{oid} '{oname}', {d}) → {tag}")
        else:
            lines.append(f"  Step {step}: {tool}")

        if reasoning:
            lines.append(f"           Reasoning: {reasoning}")
    return "\n".join(lines)


def format_longterm_summary(history: list) -> str:
    """Return compressed tool-usage summary with perception results (§5.7).

    Perception entries include the object lists they returned so the VLM
    can reference prior observations.
    See FIXES_FOR_April16.MD §13.
    """
    if not history:
        return "(no actions taken yet)"

    lines = []
    total_manips = 0

    for step_idx, entry in enumerate(history):
        tool = entry.get("tool", "?")

        if tool == "survey_scene":
            mm = entry.get("marker_map", {})
            n = entry.get("n_objects_detected", len(mm))
            obj_list = ", ".join(f"[{k}] {v}" for k, v in sorted(mm.items(), key=lambda x: x[0]))
            line = f"  step {step_idx+1}: perceive_scene → {n} objects"
            if obj_list:
                line += f": {obj_list}"
            lines.append(line)

        elif tool == "locate_object":
            oname = entry.get("object_name", "?")
            status = entry.get("status", "?")
            n = entry.get("n_objects_detected", entry.get("n_instances", 0))
            if status in ("found", "scene_scan"):
                mm = entry.get("marker_map", {})
                obj_list = ", ".join(f"[{k}] {v}" for k, v in sorted(mm.items(), key=lambda x: x[0]))
                line = f"  step {step_idx+1}: perceive_find_object('{oname}') → {status}"
                if obj_list:
                    line += f" ({n}): {obj_list}"
            else:
                line = f"  step {step_idx+1}: perceive_find_object('{oname}') → NOT VISIBLE"
            lines.append(line)

        elif tool == "grasp":
            oname = entry.get("object_name", "?")
            ok = "succeeded" if entry.get("success") else "failed"
            lines.append(f"  step {step_idx+1}: grasp_and_remove({oname}): {ok}")
            total_manips += 1

        elif tool == "push":
            oname = entry.get("object_name", "?")
            d = entry.get("direction", "?")
            ok = "succeeded" if entry.get("success") else "failed"
            dist = entry.get("distance_cm")
            dist_str = f" {dist:.0f}cm" if dist else ""
            lines.append(f"  step {step_idx+1}: push({oname}, {d}{dist_str}): {ok}")
            total_manips += 1

        elif tool == "error":
            lines.append(f"  step {step_idx+1}: ERROR — {entry.get('note', 'parse error')[:80]}")

    lines.append(f"Total steps: {len(history)} | Manipulations consumed: {total_manips}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# GT annotated image
# ---------------------------------------------------------------------------

def save_gt_annotated_image(demo, q_desc: dict, occ_stats: dict, save_path: str):
    """Save an RGB image annotated with GT object roles and bounding boxes."""
    import pybullet as p

    rgb, _, seg = demo.env.camera.get_cam_img_pybullet()
    annotated = (rgb.astype(np.float32) * 0.7).clip(0, 255).astype(np.uint8)
    H, W = annotated.shape[:2]
    target_name = q_desc.get("target_name")
    comparison = q_desc.get("comparison_object")
    cover = q_desc.get("cover_object")
    ROLE_COLORS = {
        "TARGET": (0, 0, 255), "COMPARE": (255, 165, 0),
        "COVER": (0, 165, 255), "OTHER": (160, 160, 160),
    }
    font = cv2.FONT_HERSHEY_SIMPLEX
    for oid, oname in zip(demo.env.obj_ids, demo.env.obj_names):
        mask = (seg == oid)
        if mask.sum() < 10:
            continue
        if oname == target_name:
            role = "TARGET"
        elif oname == comparison:
            role = "COMPARE"
        elif oname == cover:
            role = "COVER"
        else:
            role = "OTHER"
        color = ROLE_COLORS[role]
        thickness = 3 if role != "OTHER" else 1
        ys, xs = np.where(mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        if role != "OTHER":
            label, fs = f"{role}: {oname}", 0.5
        else:
            label, fs = oname, 0.35
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)
        cv2.rectangle(annotated, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
        cv2.putText(annotated, label, (x1+2, y1-4), font, fs, (255,255,255), 1, cv2.LINE_AA)

    question = q_desc.get("question", "")
    gt_answer = q_desc.get("gt_answer", "")
    qtype = q_desc.get("question_type", "")
    y_off = 20
    for line in [f"[{qtype}] Q: {question}", f"GT: {gt_answer}"]:
        (tw, th), _ = cv2.getTextSize(line, font, 0.5, 1)
        cv2.rectangle(annotated, (0, y_off-th-4), (tw+8, y_off+4), (0,0,0), -1)
        cv2.putText(annotated, line, (4, y_off), font, 0.5, (255,255,255), 1, cv2.LINE_AA)
        y_off += th + 12
    cv2.imwrite(save_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))


# =====================================================================
#  MANIPULATION TOOLS — Grasp (GraspGen hybrid) & Push
# =====================================================================
#
# Implements the 6-DOF GraspGen pipeline (test_graspgen.py) and the
# directional push tool (test_push.py) for use in the agentic loop.
#
# ALL masks come from SAM3 — no GT segmentation is used.
#   - Grasp: initial SAM mask from perception; re-perception between
#     attempts uses SAM3 with a point prompt at the previous centroid.
#   - Push: target mask from perception; "occupied space" built from
#     the union of all SAM masks in the last perception step.
#
# Grasp: 3 × 6-DOF attempts per object.  GraspGen diffusion →
#   geometric filter (angle/contact/table) → angle-first ranking,
#   mask dilation, re-perceive per attempt.  No collision filter and
#   no IK-abort (both hurt performance in dense clutter — see
#   GRASPING_EXPERIMENTS §3 / valts comparison).
#
# Frame conversion:  R_ee = R_graspgen × R_GRIP_TO_EE
#   with  R_GRIP_TO_EE = Rz(−π/2) · Ry(−π/2)
# (Replaces the older "Ry(−π/2) inverse + 90° Z finger offset" combo
#  which was mathematically equivalent but ad-hoc; the Rz·Ry form
#  explains the mapping as: GraspGen mesh frame → Robotiq URDF base
#  frame (Rz −π/2, because URDF has Y = finger-open, GraspGen has
#  X = finger-open) → EE frame (Ry −π/2 from arm_gripper_joint).)
#
# Push: closed-gripper sweep through object in image-relative direction,
#   descent point found via segmentation ray-trace over SAM masks.
# =====================================================================

from scipy.spatial.transform import Rotation as _R
import pybullet as _pb

# ── Grasp constants ──────────────────────────────────────────────────

# Load CLARO-specific settings from benchmark config (single source of truth)
import yaml as _yaml
with open(os.path.join(os.path.dirname(__file__), "config", "benchmark.yaml")) as _f:
    _BENCH = _yaml.safe_load(_f)
_CLARO_CFG = _BENCH.get("claro", {})

_GRIPPER_DEPTH      = 0.195     # Robotiq 2F-140 base → fingertip (m)
_TABLE_Z            = 0.785     # table surface z in robot frame (m)
_MAX_APPROACH_DEG   = float(_CLARO_CFG.get("max_approach_deg", 60.0))
_MAX_CONTACT_DIST   = 0.08      # max contact-to-centroid distance (m)
_MIN_GRASP_CONF     = float(_CLARO_CFG.get("min_grasp_conf", 0.65))
_MASK_BORDER_FRAC   = float(_CLARO_CFG.get("mask_border_frac", 0.10))

_N_4DOF_ATTEMPTS    = int(_CLARO_CFG.get("n_4dof_attempts", 0))
_N_6DOF_ATTEMPTS    = int(_CLARO_CFG.get("n_6dof_attempts", 2))
_SETTLE_STEPS       = 60        # physics steps between attempts

# GraspGen-frame → EE-frame conversion (Valts's corrected transform).
#   R_ee = R_graspgen · R_GRIP_TO_EE
#   R_GRIP_TO_EE = Rz(−π/2) · Ry(−π/2)
# No separate finger-offset multiplication is applied.
_R_GRIP_TO_EE = _R.from_euler('z', -np.pi / 2) * _R.from_euler('y', -np.pi / 2)

# Friction boost
_FINGER_LAT_FRIC  = 2.0
_FINGER_SPIN_FRIC = 0.5
_FINGER_ROLL_FRIC = 0.01
_OBJ_LAT_FRIC     = 1.5
_OBJ_SPIN_FRIC    = 0.3
_OBJ_ROLL_FRIC    = 0.01

# ── Push constants ───────────────────────────────────────────────────

_PUSH_DISTANCE      = 0.10     # sweep distance from descent point (m)
_MIN_CLEARANCE_PX   = 60       # pixels of clear space for gripper descent (~10cm)
_MAX_PUSH_ATTEMPTS  = 2

# Direction mapping: image direction → world-frame unit vector
#   Image left  → world −X,  Image right → world +X
#   Image up    → world +Y,  Image down  → world −Y
_DIRECTION_VECTORS = {
    "left":  np.array([-1.0,  0.0,  0.0]),
    "right": np.array([ 1.0,  0.0,  0.0]),
    "up":    np.array([ 0.0,  1.0,  0.0]),
    "down":  np.array([ 0.0, -1.0,  0.0]),
}

# Anti-push direction in image coords (row_step, col_step).
# Used to trace away from object to find empty descent space.
_ANTI_PUSH_IMAGE = {
    "left":  ( 0,  1),   # push left  → trace right
    "right": ( 0, -1),
    "up":    ( 1,  0),   # push up    → trace down
    "down":  (-1,  0),
}

# Finger yaw: wide side of closed gripper faces push direction
_PUSH_FINGER_YAW = {
    "left":  np.pi / 2,
    "right": np.pi / 2,
    "up":    0.0,
    "down":  0.0,
}


def set_finger_offset(degrees: float):
    """Deprecated.  No-op retained for backward compatibility.

    The grasp pipeline now uses Valts's corrected ``R_GRIP_TO_EE``
    (``Rz(−π/2) · Ry(−π/2)``) which already produces the correct finger
    alignment for the Robotiq 2F-140 — no additional rotation is needed.
    This function is kept so older call sites do not break, but any
    non-zero value is ignored with a warning.
    """
    if abs(degrees) > 1e-6:
        print(f"[tools] warning: --finger_offset_deg={degrees}° is ignored; "
              f"the new R_GRIP_TO_EE already handles finger alignment.")


# ── SAM-based re-perception ─────────────────────────────────────────

def build_sam_occupancy(detections: List[dict], shape: Tuple[int, int]) -> np.ndarray:
    """Build a combined binary occupancy mask from all SAM detection masks.

    Args:
        detections:  List of detection dicts from perceive_scene/find/obstructors,
                     each with a ``"mask"`` key (H, W) bool array.
        shape:       (H, W) of the output mask.

    Returns:
        (H, W) uint8 mask where 1 = occupied by some detected object.
    """
    occ = np.zeros(shape, dtype=np.uint8)
    for det in detections:
        m = det.get("mask")
        if m is not None:
            occ[m.astype(bool)] = 1
    return occ


def re_perceive_object(
    camera,
    sam_model: SAM,
    prev_mask: np.ndarray,
    obj_id: int = None,
    verbose: bool = True,
) -> Optional[np.ndarray]:
    """Get a fresh SAM3 mask for an object after the scene may have changed.

    Called between grasp attempts.  A failed grasp can nudge the object,
    making the previous SAM mask centroid stale.  To handle this:

    1. If ``obj_id`` is provided, we use the **GT segmentation buffer**
       from PyBullet (returned by ``get_cam_img()``) to find the object's
       *current* pixel centroid.  This is the only GT information used —
       the actual mask still comes from SAM3.
    2. If the GT seg doesn't contain the object (e.g. it fell off the table
       or is fully occluded), we fall back to the previous mask centroid.

    Args:
        camera:     Camera object (has ``get_cam_img()``).
        sam_model:  Loaded SAM3 model.
        prev_mask:  (H, W) bool/uint8 mask from the previous attempt.
        obj_id:     PyBullet body ID of the target object (optional).
                    When provided, GT seg is used to locate the object's
                    current position for a more accurate SAM3 prompt.
        verbose:    Print diagnostics.

    Returns:
        (H, W) bool mask, or None if re-segmentation failed.
    """
    rgb, _, seg = camera.get_cam_img()
    H, W = rgb.shape[:2]

    cx, cy = None, None
    source = None

    # Strategy 1: use GT seg to find current object centroid
    if obj_id is not None and seg is not None:
        gt_mask = (seg == obj_id)
        gt_ys, gt_xs = np.where(gt_mask)
        if len(gt_ys) >= 5:
            cy, cx = int(np.mean(gt_ys)), int(np.mean(gt_xs))
            source = "gt_seg"

    # Strategy 2: fall back to previous SAM mask centroid
    if cx is None:
        ys, xs = np.where(prev_mask.astype(bool))
        if len(ys) >= 5:
            cy, cx = int(np.mean(ys)), int(np.mean(xs))
            source = "prev_mask"

    if cx is None:
        if verbose:
            print("  [re-perceive] Cannot locate object — "
                  "GT seg empty and prev mask too small")
        return None

    if verbose:
        print(f"  [re-perceive] Prompting SAM3 at ({cx},{cy}) via {source}")

    # SAM3 point prompt at located centroid
    mask = _sam_segment(sam_model, rgb, cx, cy, verbose=verbose,
                        label="re-perceive")
    if mask is not None and int(mask.sum()) >= 20:
        return mask
    if verbose:
        print(f"  [re-perceive] SAM3 returned no mask at ({cx}, {cy})")
    return None


# ── Point cloud helpers ──────────────────────────────────────────────

# Module-level cap on point-cloud size fed to GraspGen.  Tunable at startup
# via ``set_num_pc_points(...)`` (driven by ``--num_pc_points`` CLI flag).
#
# Default 4000 matches GraspGen's published demos.  At img_size=1024, a
# typical dilated mask has 20–80 k pixels; passing the full cloud causes
# ``torch.cdist(X, X)`` inside GraspGen's knn_points to blow up with
# ``CUDA error: invalid configuration argument`` (observed ep_010 of
# rollout_vlm_20260417_030531).
_MAX_PC_POINTS = 4000


def set_num_pc_points(n: int) -> None:
    """Set the hard ceiling on point-cloud size passed to GraspGen.

    Called once at startup from ``demo.py`` with the value of
    ``--num_pc_points``.  Values ≤ 0 disable the subsample (not recommended —
    CUDA cdist will crash on dense masks at 1024²).
    """
    global _MAX_PC_POINTS
    _MAX_PC_POINTS = int(n)


def _build_pc_from_mask(camera, cam_to_robot_base, mask):
    """Binary mask + depth → robot-frame point cloud (N, 3).

    If the masked cloud has more than ``_MAX_PC_POINTS`` points, a random
    subsample (no replacement) is taken before coordinate-frame conversion.
    Uses a local ``numpy.random`` Generator seeded per-call from the mask's
    hash so repeated calls on identical inputs are deterministic.
    """
    pc_cam = camera.get_pointcloud()           # (H, W, 3) OpenCV convention
    mask_flat = mask.reshape(-1).astype(bool)
    obj_cam = pc_cam.reshape(-1, 3)[mask_flat]
    if len(obj_cam) < 10:
        return np.zeros((0, 3))

    # ── Subsample to keep GraspGen's cdist tractable ──
    if _MAX_PC_POINTS > 0 and len(obj_cam) > _MAX_PC_POINTS:
        # Deterministic per-mask seed — keeps identical inputs reproducible
        # while still decorrelating across calls within an episode.
        seed = int(mask_flat.sum()) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(obj_cam), size=_MAX_PC_POINTS, replace=False)
        obj_cam = obj_cam[idx]

    obj = obj_cam.copy()
    obj[:, 1] = -obj[:, 1]                    # OpenCV→world Y flip
    obj[:, 2] = -obj[:, 2]                    # OpenCV→world Z flip
    hom = np.vstack([obj.T, np.ones((1, len(obj)))])
    return (cam_to_robot_base @ hom)[:3].T


def _dilate_mask(mask, border_frac):
    """Dilate binary mask by fraction of bbox diagonal."""
    if border_frac <= 0:
        return mask
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return mask
    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]
    diag = np.sqrt((r_max - r_min + 1)**2 + (c_max - c_min + 1)**2)
    radius = max(1, int(round(border_frac * diag)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)


def _robot_to_pixel(pos_robot, cam_to_robot_base, intrinsics):
    """Project robot-frame 3D point to image pixel (row, col)."""
    T_inv = np.linalg.inv(cam_to_robot_base)
    p = (T_inv @ np.append(pos_robot, 1.0))[:3]
    x_cv, y_cv, z_cv = p[0], -p[1], -p[2]
    if z_cv <= 0:
        return None
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    u = fx * x_cv / z_cv + cx
    v = fy * y_cv / z_cv + cy
    return int(round(v)), int(round(u))


def _pixel_to_world(camera, cam_to_robot_base, row, col):
    """Single image pixel → world (x, y, z) via point cloud."""
    pc_cam = camera.get_pointcloud()
    pt = pc_cam[row, col].copy()
    pt[1] = -pt[1]
    pt[2] = -pt[2]
    hom = np.array([pt[0], pt[1], pt[2], 1.0])
    return (cam_to_robot_base @ hom)[:3]


# ── GraspGen inference ───────────────────────────────────────────────

def _run_graspgen(pc_robot, sampler):
    """Run GraspGen diffusion → (K, 4, 4) poses + (K,) confidences."""
    from grasp_gen.grasp_server import GraspGenSampler
    g, c = GraspGenSampler.run_inference(
        pc_robot.astype(np.float32), sampler,
        grasp_threshold=-1.0,
        num_grasps=500,
        topk_num_grasps=200,
        min_grasps=20,
        max_tries=5,
    )
    if len(g) == 0:
        return np.zeros((0, 4, 4)), np.zeros((0,))
    return g.cpu().numpy(), c.cpu().numpy()


# ── Grasp geometric filters ─────────────────────────────────────────

def _make_topdown_quat(finger_yaw):
    """EE quaternion for straight-down approach with given finger yaw."""
    c, s = np.cos(finger_yaw), np.sin(finger_yaw)
    R_grip = np.array([[ c,  s,  0],
                        [ s, -c,  0],
                        [ 0,  0, -1]])
    R_ee = _R.from_matrix(R_grip) * _R_GRIP_TO_EE
    return tuple(R_ee.as_quat())


def _filter_6dof(grasps_np, confs_np, centroid):
    """6-DOF filter: angle ≤ 60°, contact ≤ 8 cm from centroid, above table."""
    results = []
    for i in range(len(grasps_np)):
        pose = grasps_np[i]
        pos = pose[:3, 3]
        approach = pose[:3, 2]
        contact = pos + _GRIPPER_DEPTH * approach
        angle = np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))
        dist = np.linalg.norm(contact - centroid)
        if angle > _MAX_APPROACH_DEG or dist > _MAX_CONTACT_DIST or pos[2] < _TABLE_Z:
            continue
        # R_ee = R_graspgen · R_GRIP_TO_EE (no separate finger offset —
        # R_GRIP_TO_EE = Rz(−π/2) · Ry(−π/2) already handles finger
        # alignment for the Robotiq 2F-140).
        R_ee = _R.from_matrix(pose[:3, :3]) * _R_GRIP_TO_EE
        results.append(dict(
            pos=tuple(pos), quat_ee=tuple(R_ee.as_quat()),
            conf=float(confs_np[i]), angle_vert=float(angle),
            contact_dist=float(dist), dof=6,
        ))
    return results


def _filter_4dof(grasps_np, confs_np, centroid,
                 mask, cam_to_robot_base, intrinsics):
    """4-DOF filter: mask projection, horizontal distance, above table.

    The mask here is the SAM3-predicted mask (not GT seg).
    """
    H, W = mask.shape[:2]
    results = []
    for i in range(len(grasps_np)):
        pose = grasps_np[i]
        pos = pose[:3, 3]
        if pos[2] < _TABLE_Z:
            continue
        if np.linalg.norm(pos[:2] - centroid[:2]) > _MAX_CONTACT_DIST:
            continue
        px = _robot_to_pixel(pos, cam_to_robot_base, intrinsics)
        if px is None:
            continue
        row, col = px
        if not (0 <= row < H and 0 <= col < W and mask[row, col] > 0):
            continue
        finger_dir = pose[:3, 0]
        # No finger offset — R_GRIP_TO_EE (Rz(−π/2) · Ry(−π/2)) already
        # aligns the Robotiq 2F-140 fingers correctly.
        finger_yaw = float(np.arctan2(finger_dir[1], finger_dir[0]))
        results.append(dict(
            pos=tuple(pos), quat_ee=_make_topdown_quat(finger_yaw),
            conf=float(confs_np[i]), angle_vert=0.0,
            contact_dist=float(np.linalg.norm(pos[:2] - centroid[:2])),
            finger_yaw=finger_yaw, dof=4,
        ))
    return results


def _rank_angle_first(grasps):
    """Angle-first ranking: most vertical first, confidence tiebreaker."""
    if not grasps:
        return None
    return sorted(grasps, key=lambda g: (g["angle_vert"], -g["conf"]))[0]


# ── Friction boost ───────────────────────────────────────────────────

def _boost_friction(env, obj_id):
    """Boost gripper pad + object friction for stable grasps."""
    for pad in ("left_inner_finger_pad_joint",
                "right_inner_finger_pad_joint"):
        link_id = env.joints[pad].id
        _pb.changeDynamics(env.robot_id, link_id,
                           lateralFriction=_FINGER_LAT_FRIC,
                           spinningFriction=_FINGER_SPIN_FRIC,
                           rollingFriction=_FINGER_ROLL_FRIC)
    _pb.changeDynamics(obj_id, -1,
                       lateralFriction=_OBJ_LAT_FRIC,
                       spinningFriction=_OBJ_SPIN_FRIC,
                       rollingFriction=_OBJ_ROLL_FRIC)


# ── FSM grasp execution ─────────────────────────────────────────────

def _fsm_grasp(env, grasp, obj_id):
    """Execute one grasp attempt.  Returns (grasped: bool, placed: bool)."""
    bx, by, bz = grasp["pos"]
    orn = grasp["quat_ee"]
    tz = env.TARGET_ZONE_POS
    z_grasp = np.clip(bz, *env.ee_position_limit[2])

    # Fingertip-floor guard (FIXES_FOR_April18 P1-3): keep the fingertip at
    # least 0.5 cm above the table surface so the descent can't aim below
    # it even for very low grasps.  Since ``bz`` is the gripper-base z and
    # the fingertip is ``_GRIPPER_DEPTH`` below that, the minimum base-z
    # is ``_TABLE_Z + 0.005 + _GRIPPER_DEPTH``.
    _Z_GRASP_MIN = _TABLE_Z + 0.005 + _GRIPPER_DEPTH
    if z_grasp < _Z_GRASP_MIN:
        # Don't silently clamp without a trace — this usually signals a
        # low-quality grasp (finger-below-table) that should be noted.
        print(f"    [_fsm_grasp] z_grasp={z_grasp:.3f} below floor "
              f"{_Z_GRASP_MIN:.3f} — clamping (fingertip would be below table)")
        z_grasp = _Z_GRASP_MIN

    # OPEN → APPROACH → DESCEND
    env.move_gripper(0.085)
    env.move_ee([bx, by, env.GRIPPER_MOVING_HEIGHT, orn])
    env.move_ee([bx, by, z_grasp, orn])

    # Safety check: if the EE ended up far above the target z (>3 cm),
    # the grasp is hopeless (IK couldn't reach the pose) — abort early
    # instead of closing gripper on air and wasting time on lift/transport.
    try:
        import pybullet as _p
        ee_pos, _ = _p.getLinkState(env.robot_id, env.eef_id)[0:2]
        ik_dz = float(ee_pos[2] - z_grasp)
        if ik_dz > 0.03:
            print(f"\n    [_fsm_grasp] EE parked {ik_dz*100:.1f} cm above "
                  f"target z ({ee_pos[2]:.3f} vs {z_grasp:.3f}) — aborting")
            return False, False
    except Exception:
        pass

    # CLOSE → SETTLE
    env.auto_close_gripper(check_contact=True)
    for _ in range(40):
        env.step_simulation()

    # LIFT (+20 cm)
    env.move_ee([bx, by, z_grasp + 0.20, orn])
    for _ in range(40):
        env.step_simulation()

    # CHECK
    grasped_ids = env.check_grasped_id()
    if not (len(grasped_ids) == 1 and grasped_ids[0] == obj_id):
        return False, False

    # TRANSPORT → RELEASE → RETRACT
    env.move_ee([tz[0], tz[1], 1.25, orn])
    env.move_ee([tz[0], tz[1], tz[2] + 0.25, orn])
    env.move_gripper(0.085)
    env.move_ee([tz[0], tz[1], env.GRIPPER_MOVING_HEIGHT, orn])
    for _ in range(20):
        env.step_simulation()

    placed = env.check_target_reached(obj_id)
    return True, placed


# ── Full grasp-and-remove pipeline ───────────────────────────────────

def execute_grasp_and_remove(
    demo,
    obj_id: int,
    sam_mask: np.ndarray,
    sam_model: SAM,
    graspgen_sampler,
    verbose: bool = True,
) -> dict:
    """Run the 3 × 6-DOF GraspGen pipeline using SAM3 masks.

    Re-perceives with SAM3 (point prompt at previous centroid) before
    each retry.  Grasps are filtered by approach angle (≤ 60° from
    vertical), contact-to-centroid distance (≤ 8 cm), and table
    clearance, then ranked angle-first (most vertical grasps first,
    confidence as tiebreaker).  The corrected ``R_GRIP_TO_EE`` transform
    (``Rz(−π/2) · Ry(−π/2)``) is used — no finger-offset workaround
    is needed.  No collision filter or IK-abort (both hurt performance
    in dense clutter; see GRASPING_EXPERIMENTS §3 / valts comparison).

    Args:
        demo:              RobotEnvUI instance.
        obj_id:            PyBullet body ID of the target object.
        sam_mask:          (H, W) bool/uint8 SAM3 mask from the perception step.
        sam_model:         Loaded SAM3 model for re-perception.
        graspgen_sampler:  Loaded GraspGenSampler.
        verbose:           Print per-attempt diagnostics.

    Returns:
        dict: success (placed in tray), grasped (lifted), n_attempts,
              attempt_details.
    """
    env = demo.env
    camera = env.camera
    cam2rb = env.cam_to_robot_base
    intrinsics = camera.intrinsics

    _boost_friction(env, obj_id)

    total_attempts = _N_4DOF_ATTEMPTS + _N_6DOF_ATTEMPTS
    attempt_details = []
    grasped = False
    placed = False
    current_mask = sam_mask.astype(np.uint8) if sam_mask.dtype != np.uint8 else sam_mask

    for attempt in range(total_attempts):
        dof = 4 if attempt < _N_4DOF_ATTEMPTS else 6
        n_pixels = int(current_mask.astype(bool).sum())

        detail = dict(attempt=attempt, dof=dof, n_pixels=n_pixels,
                      exec_result="no_feasible_grasps", n_filtered=0)

        if n_pixels < 20:
            detail["exec_result"] = "barely_visible"
            attempt_details.append(detail)
            if verbose:
                print(f"    attempt {attempt} [{dof}D]: barely visible ({n_pixels}px)")
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            # Re-perceive for next attempt
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        # ── Build point clouds from SAM mask ──
        pc_object = _build_pc_from_mask(camera, cam2rb, current_mask)
        if len(pc_object) < 50:
            detail["exec_result"] = "too_few_points"
            attempt_details.append(detail)
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        centroid = pc_object.mean(0)
        dilated = _dilate_mask(current_mask, _MASK_BORDER_FRAC)
        pc_context = _build_pc_from_mask(camera, cam2rb, dilated)

        # Guard: GraspGen's forward_inference does
        #     depth.reshape([-1, num_points, 3])
        # which crashes the entire process with
        #     "cannot reshape tensor of 0 elements"
        # when ``pc_context`` has 0 points (rare but can happen if the
        # dilated mask drifts onto background-only / out-of-frustum
        # pixels).  Treat as a soft attempt failure instead of letting
        # the RuntimeError escape and kill the episode.
        if len(pc_context) < 10:
            detail["exec_result"] = "too_few_context_points"
            attempt_details.append(detail)
            if verbose:
                print(f"    attempt {attempt} [{dof}D]: skipping — context PC has "
                      f"{len(pc_context)} points (< 10)")
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        # ── GraspGen inference ──
        # Wrapped in try/except: CUDA kernel-launch failures inside
        # GraspGen's cdist (if the subsample cap were ever disabled, or on
        # transient driver hiccups) should abort *this attempt* only, not
        # the whole episode.  We also clear the CUDA cache between attempts
        # to prevent slow memory growth across a long rollout.
        try:
            grasps_raw, confs_raw = _run_graspgen(pc_context, graspgen_sampler)
        except RuntimeError as e:
            msg = str(e)
            # Treat ANY GraspGen RuntimeError as a soft attempt failure.
            # Originally we only caught CUDA-prefixed errors, but
            # ``cannot reshape tensor of 0 elements`` (zero-point PC, which
            # already has an upstream guard now but might still happen via
            # other code paths) used to crash whole episodes.  Any
            # GraspGen-internal failure should kill the attempt only.
            is_cuda = ("CUDA" in msg or "cuda" in msg or "cudnn" in msg)
            tag = "cuda_error" if is_cuda else "graspgen_runtime_error"
            if True:
                if verbose:
                    label = "CUDA" if is_cuda else "RuntimeError"
                    print(f"    attempt {attempt} [{dof}D]: GraspGen {label} — "
                          f"skipping ({msg.splitlines()[0][:120]})")
                detail["exec_result"] = tag
                attempt_details.append(detail)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                for _ in range(_SETTLE_STEPS):
                    env.step_simulation()
                new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
                if new_mask is not None:
                    current_mask = new_mask.astype(np.uint8)
                continue
            # (unreachable: every RuntimeError above hits ``continue``)

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        if len(grasps_raw) == 0:
            attempt_details.append(detail)
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        # ── Filter (using SAM mask, not GT) ──
        if dof == 4:
            filtered = _filter_4dof(grasps_raw, confs_raw, centroid,
                                    current_mask, cam2rb, intrinsics)
        else:
            filtered = _filter_6dof(grasps_raw, confs_raw, centroid)
        detail["n_filtered"] = len(filtered)

        if not filtered:
            attempt_details.append(detail)
            if verbose:
                print(f"    attempt {attempt} [{dof}D]: 0/{len(grasps_raw)} "
                      f"survived filter")
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        # ── Rank → top-1 ──
        best = _rank_angle_first(filtered)
        detail["grasp_angle"] = best["angle_vert"]
        detail["grasp_conf"] = best["conf"]

        if verbose:
            print(f"    attempt {attempt} [{dof}D]: "
                  f"{len(filtered)}/{len(grasps_raw)} grasps, "
                  f"angle={best['angle_vert']:.1f}° "
                  f"conf={best['conf']:.3f}", end="", flush=True)

        # ── Confidence gate — skip low-quality grasps ──
        if best["conf"] < _MIN_GRASP_CONF:
            detail["exec_result"] = "low_confidence"
            attempt_details.append(detail)
            if verbose:
                print(f" → skipped (conf < {_MIN_GRASP_CONF})")
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
            if new_mask is not None:
                current_mask = new_mask.astype(np.uint8)
            continue

        # ── Execute ──
        # Store the executed grasp pose for logging
        detail["grasp_pos"] = list(best["pos"])
        detail["grasp_quat_ee"] = list(best["quat_ee"])
        if attempt > 0:
            env.reset_robot()
            for _ in range(10):
                env.step_simulation()
            _boost_friction(env, obj_id)

        g, p = _fsm_grasp(env, best, obj_id)

        if g and p:
            detail["exec_result"] = "placed"
            grasped, placed = True, True
            if verbose:
                print(" → PLACED ✓")
        elif g:
            detail["exec_result"] = "grasped_dropped"
            grasped = True
            if verbose:
                print(" → GRASPED but dropped")
        else:
            detail["exec_result"] = "no_contact"
            if verbose:
                print(" → no contact")

        attempt_details.append(detail)

        if g:   # grasped (placed or dropped) — stop retrying
            break

        # Settle + re-perceive before next attempt
        for _ in range(_SETTLE_STEPS):
            env.step_simulation()
        new_mask = re_perceive_object(camera, sam_model, current_mask, obj_id, verbose)
        if new_mask is not None:
            current_mask = new_mask.astype(np.uint8)

    return dict(
        success=placed,
        grasped=grasped,
        n_attempts=len(attempt_details),
        attempt_details=attempt_details,
    )


# ── Push helpers ─────────────────────────────────────────────────────

def _find_push_params(camera, cam_to_robot_base, target_mask, occupancy_mask,
                      direction):
    """Find descent point via ray-trace over SAM occupancy mask.

    Traces from the target object centroid in the anti-push direction.
    Uses ``occupancy_mask`` (union of all SAM masks from last perception)
    to detect occupied pixels, avoiding descent into any object.

    Returns dict with descent_world, z_push, centroid_world,
    or None if no clear space found.
    """
    H, W = occupancy_mask.shape[:2]

    # Target centroid in image
    ys, xs = np.where(target_mask.astype(bool))
    n_pixels = len(ys)
    if n_pixels < 20:
        return None
    cr, cc = int(np.mean(ys)), int(np.mean(xs))

    # Target centroid in world (for z)
    obj_pc = _build_pc_from_mask(camera, cam_to_robot_base,
                                 target_mask.astype(np.uint8))
    if len(obj_pc) < 10:
        return None
    centroid_world = obj_pc.mean(0)

    # Ray-trace in anti-push direction over the SAM occupancy mask
    dr, dc = _ANTI_PUSH_IMAGE[direction]
    clear_count = 0
    edge_step = None
    descent_r, descent_c = None, None

    for step in range(1, max(H, W)):
        r = cr + dr * step
        c = cc + dc * step
        if r < 0 or r >= H or c < 0 or c >= W:
            break

        if occupancy_mask[r, c] > 0:      # pixel occupied by some object
            clear_count = 0
            edge_step = None
        else:
            if edge_step is None:
                edge_step = step
            clear_count += 1
            if clear_count >= _MIN_CLEARANCE_PX:
                mid = _MIN_CLEARANCE_PX // 2
                descent_r = cr + dr * (edge_step + mid)
                descent_c = cc + dc * (edge_step + mid)
                break

    if descent_r is None:
        return None

    descent_r = int(np.clip(descent_r, 0, H - 1))
    descent_c = int(np.clip(descent_c, 0, W - 1))

    descent_world = _pixel_to_world(camera, cam_to_robot_base,
                                    descent_r, descent_c)

    # Push z — place the fingertip 3 cm above the table, OR just above the
    # object's top if the object is taller than 3 cm (so the closed
    # gripper sweeps *over* the object surface, not through its middle).
    #
    # Previously we used ``centroid_world[2] + _GRIPPER_DEPTH`` which put
    # the fingertip at the object's z-centroid — half-height for tall
    # objects, below-table for flat ones.  See FIXES_FOR_April18 P1-3.
    table_z = float(obj_pc[:, 2].min())           # lowest seen point ≈ table
    obj_top = float(obj_pc[:, 2].max())
    obj_height = max(0.0, obj_top - table_z)
    # Fingertip above table: 3 cm clearance, or object_top + small margin
    fingertip_z = table_z + max(0.03, obj_height + 0.005)
    z_push = fingertip_z + _GRIPPER_DEPTH

    return dict(
        descent_world=descent_world,
        z_push=z_push,
        centroid_world=centroid_world,
    )


def _fsm_push(env, descent_xy, z_push, push_direction, push_yaw,
              push_distance):
    """Close gripper → descend into empty space → sweep through object."""
    dx, dy = descent_xy
    z = np.clip(z_push, *env.ee_position_limit[2])
    orn = _make_topdown_quat(push_yaw)
    d = push_direction

    ex = dx + d[0] * push_distance
    ey = dy + d[1] * push_distance

    # Close gripper (paddle mode)
    env.move_gripper(0.0)
    for _ in range(30):
        env.step_simulation()

    # Move above descent point → descend → sweep → lift
    env.move_ee([dx, dy, env.GRIPPER_MOVING_HEIGHT, orn])
    env.move_ee([dx, dy, z, orn])
    env.move_ee([ex, ey, z, orn])
    for _ in range(40):
        env.step_simulation()
    env.move_ee([ex, ey, env.GRIPPER_MOVING_HEIGHT, orn])


# ── Full push pipeline ───────────────────────────────────────────────

def execute_push(
    demo,
    obj_id: int,
    direction: str,
    target_mask: np.ndarray,
    occupancy_mask: np.ndarray,
    distance_cm: float = None,
    verbose: bool = True,
) -> dict:
    """Push an object in a direction using the closed gripper.

    Uses SAM3 masks only — ``target_mask`` for the object being pushed,
    ``occupancy_mask`` (union of all perception masks) for collision-free
    descent point finding.

    Args:
        demo:            RobotEnvUI instance.
        obj_id:          PyBullet body ID of the object to push.
        direction:       One of "left", "right", "up", "down" (image-relative).
        target_mask:     (H, W) SAM3 mask of the object to push.
        occupancy_mask:  (H, W) combined SAM mask of all detected objects.
        distance_cm:     Push sweep distance in cm.  If None, uses default
                         (10 cm).  Clamped to [3, 20] cm.
        verbose:         Print diagnostics.

    Returns:
        dict: success (push executed), direction, distance_cm, n_attempts,
              attempt_details.
    """
    if direction not in _DIRECTION_VECTORS:
        return dict(success=False, direction=direction, n_attempts=0,
                    attempt_details=[],
                    note=f"Invalid direction '{direction}'. "
                         f"Use one of: left, right, up, down.")

    # Resolve push distance: VLM-provided (clamped) or default
    if distance_cm is not None:
        push_dist_m = np.clip(float(distance_cm), 3.0, 20.0) / 100.0
    else:
        push_dist_m = _PUSH_DISTANCE   # default 0.10 m (10 cm)
    actual_cm = push_dist_m * 100.0

    env = demo.env
    camera = env.camera
    cam2rb = env.cam_to_robot_base
    push_dir = _DIRECTION_VECTORS[direction]
    push_yaw = _PUSH_FINGER_YAW[direction]

    executed = False
    attempt_details = []

    for attempt in range(_MAX_PUSH_ATTEMPTS):
        params = _find_push_params(camera, cam2rb, target_mask,
                                   occupancy_mask, direction)

        detail = dict(attempt=attempt, direction=direction,
                      distance_cm=actual_cm,
                      exec_result="no_clear_space")

        if params is None:
            if verbose:
                print(f"    push attempt {attempt}: no clear space "
                      f"for {direction} push")
            attempt_details.append(detail)
            for _ in range(_SETTLE_STEPS):
                env.step_simulation()
            continue

        dw = params["descent_world"]
        if verbose:
            cw = params["centroid_world"]
            print(f"    push attempt {attempt}: {direction} {actual_cm:.0f}cm "
                  f"descent=({dw[0]:.3f},{dw[1]:.3f}) "
                  f"obj=({cw[0]:.3f},{cw[1]:.3f})")

        if attempt > 0:
            env.reset_robot()
            for _ in range(10):
                env.step_simulation()

        _fsm_push(env, dw[:2], params["z_push"], push_dir, push_yaw,
                  push_dist_m)

        for _ in range(_SETTLE_STEPS):
            env.step_simulation()

        detail["exec_result"] = "executed"
        detail["descent_point"] = list(dw)
        detail["z_push"] = float(params["z_push"])
        detail["centroid_world"] = list(params["centroid_world"])
        executed = True
        attempt_details.append(detail)
        if verbose:
            print(f"    push executed ✓")
        break   # push executed — done

    return dict(
        success=executed,
        direction=direction,
        distance_cm=actual_cm,
        n_attempts=len(attempt_details),
        attempt_details=attempt_details,
    )


# =====================================================================
# V2 scene-graph perception tools (for demo_new.py)
# =====================================================================
# These tools implement the `describe_scene` + `find_object`
# decomposition discussed in tool-discussion.md.  They are intentionally
# separate functions so demo.py is unaffected.
# =====================================================================

VLM_SCENE_GRAPH_SYSTEM = (
    "You are an expert visual scene analyst.  Given a top-down image of "
    "objects on a table, produce a detailed scene graph in YAML format.\n\n"
    "For EACH separate physical object, provide:\n"
    "  - obj_id: sequential integer starting at 1\n"
    "  - name: most specific name you can read from visible labels; "
    "if no label, use a short descriptive name\n"
    "  - desc: 1-2 sentence rich description (color, shape, material, "
    "any text/branding visible, approximate size relative to other objects)\n"
    "  - point_norm: [row, col] object centre on a normalised "
    "[0.0, 1.0] grid (row 0=top, col 0=left).\n"
    "  - position_description: short phrase (e.g. 'top-left', 'center', "
    "'far right')\n"
    "  - relations: list of spatial relations to OTHER objects, each as "
    "[relation_type, other_obj_id]. Use ONLY these relation types:\n"
    "      on_top_of        — this object is resting on top of other_obj_id\n"
    "      under            — this object is resting under other_obj_id\n"
    "      partially_occluded_by — part of this object is hidden by other_obj_id\n"
    "      next_to          — this object is adjacent to other_obj_id\n"
    "      left-of          — this object is resting on the left of other_obj_id\n"
    "      right-of         — this object is resting on the right of other_obj_id\n"
    "      behind           — this object is resting on behind other_obj_id\n"
    "    Only include relations you are confident about.  "
    "An empty list is fine.\n\n"
    "If you see multiple identical objects, list each one separately.\n"
    "Do NOT include the table surface, floor, shadows, or background.\n\n"
    "Also provide a top-level 'scene_summary' field: a 2-3 sentence "
    "free-text description of the overall scene layout, notable "
    "occlusions, and anything that might be hidden.\n\n"
    "Return STRICT YAML.  No markdown code fences.  Example:\n"
    "scene_summary: 7 objects visible. Cluttered pile in center...\n"
    "objects:\n"
    "  - obj_id: 1\n"
    "    name: soup can\n"
    "    desc: small red can with 'ALPHABET' text\n"
    "    point_norm: [0.32, 0.49]\n"
    "    position_description: center\n"
    "    relations:\n"
    "      - [next_to, 2]\n"
    "  - obj_id: 2\n"
    "    name: yellow bottle\n"
    "    desc: cylindrical yellow squeeze bottle with white cap\n"
    "    point_norm: [0.16, 0.13]\n"
    "    position_description: top-left\n"
    "    relations:\n"
    "      - [partially_occluded_by, 3]\n"
)


def perceive_scene_v2(
    rgb: np.ndarray,
    vlm_model_name: str,
    sam_model=None,
    verbose: bool = True,
) -> Tuple[dict, np.ndarray, Dict[int, str], List[dict]]:
    """V2 scene perception — rich scene graph + optional SAM grounding.

    Returns
    -------
    scene_graph : dict
        Parsed YAML scene graph with ``scene_summary`` and ``objects`` list.
        Each object has ``obj_id``, ``name``, ``desc``, ``point_norm``,
        ``position_description``, ``relations``.
    labelled_img : np.ndarray
        Debug image with numbered labels (NOT sent to VLM).
    marker_map : dict
        ``{marker_id: name}`` — maps SAM grounding IDs to names.
        Empty if ``sam_model`` is None.
    detections : list
        Detection dicts with ``mask``, ``x``, ``y``, ``label``.
        Empty if ``sam_model`` is None.
    """
    import yaml as _yaml
    H, W = rgb.shape[:2]

    # 1. Ask the main VLM for a rich scene graph
    response = call_model(
        images=[rgb],
        prompt=(
            "Analyse this top-down image and produce the scene graph "
            "as specified.  List every separate physical object."
        ),
        system_prompt=VLM_SCENE_GRAPH_SYSTEM,
        model_name=vlm_model_name,
        temp=0.0,
        n_tokens=16384,
        disable_thinking=False,
    )

    if verbose:
        print(f"[SceneGraph] Raw response ({len(response)} chars):")
        for line in response[:1000].splitlines():
            print(f"  | {line}")
        if len(response) > 1000:
            print(f"  | ... ({len(response)} total chars)")

    # 2. Parse YAML
    scene_graph = {"scene_summary": "", "objects": []}
    try:
        # Strip any markdown code fences the VLM might have included
        clean = response.strip()
        if clean.startswith("```"):
            # Remove opening fence + optional language tag
            clean = clean.split("\n", 1)[1] if "\n" in clean else ""
        if clean.endswith("```"):
            clean = clean.rsplit("```", 1)[0]
        parsed = _yaml.safe_load(clean)
        if isinstance(parsed, dict):
            scene_graph["scene_summary"] = str(
                parsed.get("scene_summary", ""))
            raw_objects = parsed.get("objects", [])
            if isinstance(raw_objects, list):
                for obj in raw_objects:
                    if not isinstance(obj, dict):
                        continue
                    name = str(obj.get("name", "")).strip()
                    if not name or _is_non_object(name):
                        continue
                    # Normalise point_norm
                    pt = obj.get("point_norm", [0.5, 0.5])
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        row_n = float(pt[0])
                        col_n = float(pt[1])
                    else:
                        row_n, col_n = 0.5, 0.5
                    # Clamp to [0, 1]
                    row_n = max(0.0, min(1.0, row_n))
                    col_n = max(0.0, min(1.0, col_n))

                    # Parse relations
                    relations = []
                    raw_rels = obj.get("relations", [])
                    if isinstance(raw_rels, list):
                        VALID_RELS = {"on_top_of", "under",
                                      "partially_occluded_by", "next_to",
                                      "left-of", "right-of", "behind"}
                        for rel in raw_rels:
                            if (isinstance(rel, (list, tuple))
                                    and len(rel) >= 2
                                    and str(rel[0]) in VALID_RELS):
                                relations.append(
                                    [str(rel[0]), int(rel[1])])

                    scene_graph["objects"].append({
                        "obj_id": int(obj.get("obj_id", 0)),
                        "name": name,
                        "desc": str(obj.get("desc", "")),
                        "point_norm": [row_n, col_n],
                        "position_description": str(
                            obj.get("position_description", "")),
                        "relations": relations,
                    })
    except Exception as e:
        if verbose:
            print(f"[SceneGraph] YAML parse error: {e}")

    if verbose:
        n = len(scene_graph["objects"])
        print(f"[SceneGraph] Parsed {n} objects, "
              f"summary: {scene_graph['scene_summary'][:120]}")

    # 3. Optionally ground each object via SAM to produce marker IDs
    labelled_img = rgb.copy()
    marker_map: Dict[int, str] = {}
    detections: List[dict] = []

    if sam_model is not None and scene_graph["objects"]:
        masks: List[np.ndarray] = []
        for sg_obj in scene_graph["objects"]:
            row_n, col_n = sg_obj["point_norm"]
            y = int(round(row_n * max(H - 1, 1)))
            x = int(round(col_n * max(W - 1, 1)))
            mask = _sam_segment(sam_model, rgb, x, y, verbose,
                                sg_obj["name"])
            if mask is None:
                continue

            # IoU dedup — keep larger mask on collision
            dup = False
            for idx, existing in enumerate(masks):
                inter = np.logical_and(mask, existing).sum()
                union = np.logical_or(mask, existing).sum()
                if union > 0 and inter / union > 0.7:
                    if mask.sum() > existing.sum():
                        # Replace smaller with larger
                        masks[idx] = mask
                        detections[idx] = {
                            "label": sg_obj["name"],
                            "x": x, "y": y,
                            "mask": mask,
                            "sg_obj": sg_obj,
                        }
                    dup = True
                    break
            if not dup:
                masks.append(mask)
                detections.append({
                    "label": sg_obj["name"],
                    "x": x, "y": y,
                    "mask": mask,
                    "sg_obj": sg_obj,
                })

        # Build marker map and labelled debug image
        for i, det in enumerate(detections):
            mid = i + 1
            marker_map[mid] = det["label"]

        if detections:
            labelled_img = _draw_labelled_overlay(
                rgb, detections, marker_map)

    return scene_graph, labelled_img, marker_map, detections


def draw_scene_graph_overlay(
    rgb: np.ndarray,
    scene_graph: dict,
) -> np.ndarray:
    """Draw the scene graph's approximate points on an image for debug.

    Each object gets a small circle at its ``point_norm`` with a
    label "<id>: <name>".  This is saved to disk for analysis only —
    it is NEVER sent to the VLM (the VLM sees only the clean RGB).
    """
    overlay = np.ascontiguousarray(rgb.copy())
    H, W = rgb.shape[:2]
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (0, 255, 255), (255, 0, 255),
        (128, 255, 0), (0, 128, 255), (255, 128, 0),
        (128, 0, 255), (255, 0, 128), (0, 255, 128),
        (255, 128, 128), (128, 255, 128), (128, 128, 255),
    ]
    for i, obj in enumerate(scene_graph.get("objects", [])):
        oid = obj.get("obj_id", i + 1)
        name = obj.get("name", "?")
        pt = obj.get("point_norm", [0.5, 0.5])
        row_n = float(pt[0]) if len(pt) > 0 else 0.5
        col_n = float(pt[1]) if len(pt) > 1 else 0.5
        y = int(round(row_n * max(H - 1, 1)))
        x = int(round(col_n * max(W - 1, 1)))
        color = colors[i % len(colors)]
        # Filled circle + white outline for visibility on any background
        cv2.circle(overlay, (x, y), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (x, y), 6, color, -1, cv2.LINE_AA)
        label = f"{oid}: {name}"
        # Text with black outline for readability
        cv2.putText(overlay, label, (x + 10, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3,
                    cv2.LINE_AA)
        cv2.putText(overlay, label, (x + 10, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                    cv2.LINE_AA)
    return overlay


def format_scene_graph_block(scene_graph: dict) -> str:
    """Format the V2 scene graph as a prompt block for the VLM.

    Produces a clean text representation that serves as the mental map.
    Points are marked as approximate.
    """
    lines = []
    lines.append(f"scene_summary: \"{scene_graph.get('scene_summary', '')}\"")
    lines.append(f"n_objects: {len(scene_graph.get('objects', []))}")
    lines.append("objects:")
    for obj in scene_graph.get("objects", []):
        oid = obj.get("obj_id", "?")
        name = obj.get("name", "?")
        desc = obj.get("desc", "")
        pt = obj.get("point_norm", [0.5, 0.5])
        pos = obj.get("position_description", "")
        rels = obj.get("relations", [])

        lines.append(f"  - obj_id: {oid}")
        lines.append(f"    name: \"{name}\"")
        if desc:
            lines.append(f"    desc: \"{desc}\"")
        lines.append(f"    point_norm: [{pt[0]:.3f}, {pt[1]:.3f}]")
        if pos:
            lines.append(f"    position: \"{pos}\"")
        if rels:
            rel_strs = [f"[{r[0]}, obj_{r[1]}]" for r in rels]
            lines.append(f"    relations: {', '.join(rel_strs)}")
    return "\n".join(lines)


def _draw_labelled_overlay(
    rgb: np.ndarray,
    detections: List[dict],
    marker_map: Dict[int, str],
) -> np.ndarray:
    """Draw numbered labels + translucent masks on an image (debug only)."""
    overlay = np.ascontiguousarray(rgb.copy())
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (0, 255, 255), (255, 0, 255),
        (128, 255, 0), (0, 128, 255), (255, 128, 0),
        (128, 0, 255), (255, 0, 128), (0, 255, 128),
    ]
    for i, det in enumerate(detections):
        mid = i + 1
        name = marker_map.get(mid, "?")
        color = colors[i % len(colors)]
        mask = det.get("mask")
        if mask is not None:
            tint = np.zeros_like(overlay)
            tint[mask] = color
            overlay = cv2.addWeighted(overlay, 1.0, tint, 0.3, 0)
        x, y = det.get("x", 0), det.get("y", 0)
        label = f"{mid}: {name}"
        cv2.putText(overlay, label, (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                    cv2.LINE_AA)
    return overlay
