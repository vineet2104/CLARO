"""
claro/models.py — VLM API clients for CLARO-Agent.

Provides unified interfaces to call vision-language models
(Gemini, NVIDIA, xAI, OpenRouter) with retry logic.
"""

# Re-export everything from the top-level models.py for now.
# This allows gradual migration without breaking imports.
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    call_model,
    call_vlm,
    parse_vlm_response,
    VLM_MODEL_NAME,
    RateLimitError,
    augment_singlepass_system_prompt,
)
