import json
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union, cast
from openai import AzureOpenAI, OpenAI, AsyncOpenAI
import base64


def _resolve_api_key(api_file: str) -> str:
    """Resolve OpenAI API key: try file first, fall back to OPENAI_API_KEY env var."""
    if os.path.isfile(api_file):
        with open(api_file) as f:
            key = f.readline().strip()
            if key:
                return key
    # Fall back to environment variable (loaded from .env by demo.py)
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError(
            f"No API key found: '{api_file}' not found and OPENAI_API_KEY env var not set. "
            "Either create the file or set OPENAI_API_KEY in .env"
        )
    return key


class OpenAILLM:
    def __init__(self, api_file="api.key"):
        api_key = _resolve_api_key(api_file)
        self.client = AsyncOpenAI(api_key=api_key)
        self.system_prompt = "Please answer follows retrictly the provide format."

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        pass
