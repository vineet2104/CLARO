"""
Minimal few_shot module — converts unified conversation messages
to Gemini and OpenAI API formats.

Unified message format:
    {"role": "user"|"assistant", "text": str, "images": [np.ndarray, ...]}
"""

import io
import base64
from typing import List
from PIL import Image
import numpy as np


def to_gemini_contents(messages: List[dict], genai_types) -> list:
    """Convert unified messages to Gemini Content objects."""
    contents = []
    for msg in messages:
        role = msg.get("role", "user")
        text = msg.get("text", "")
        images = msg.get("images", [])

        parts = []
        for img_arr in images:
            if img_arr is None:
                continue
            pil_img = Image.fromarray(np.asarray(img_arr))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG")
            parts.append(
                genai_types.Part(
                    inline_data=genai_types.Blob(
                        mime_type="image/jpeg", data=buf.getvalue()
                    ),
                )
            )
        if text:
            parts.append(genai_types.Part(text=text))

        if parts:
            # Gemini uses "user" and "model" (not "assistant")
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                genai_types.Content(role=gemini_role, parts=parts)
            )
    return contents


def to_openai_messages(messages: List[dict], encode_image_fn=None) -> List[dict]:
    """Convert unified messages to OpenAI chat message format."""
    oai_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        text = msg.get("text", "")
        images = msg.get("images", [])

        content = []
        for img_arr in images:
            if img_arr is None:
                continue
            if encode_image_fn:
                b64 = encode_image_fn(img_arr)
            else:
                pil_img = Image.fromarray(np.asarray(img_arr))
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        if text:
            content.append({"type": "text", "text": text})

        if content:
            oai_messages.append({"role": role, "content": content})
    return oai_messages
