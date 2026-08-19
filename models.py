"""
models.py — VLM API routing and response parsing
==================================================

Dispatches requests to NVIDIA, Google Gemini, or OpenAI backends based on
the model name prefix.  Also handles JSON response parsing.
"""

import os
import io
import re
import json
import time
import random
import numpy as np
from PIL import Image
from typing import Callable, List

try:
    from google import genai
    from google.genai import types as genai_types
    _GEMINI_AVAILABLE = True
except ImportError:
    _GEMINI_AVAILABLE = False

from owg.gpt_utils import request_gpt, encode_image_to_base64

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VLM_MODEL_NAME = "azure/openai/gpt-5.2-codex"
NVIDIA_API_BASE_URL = "https://inference-api.nvidia.com/v1"

# Third-party gateways (added for Grok / Qwen3-VL / Gemma 4 integration).
# All three speak the OpenAI-compatible chat-completion schema, so we
# share the same payload-builder code as request_nvidia.
XAI_API_URL        = "https://api.x.ai/v1/chat/completions"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


# ---------------------------------------------------------------------------
# Per-model singlepass system-prompt augmentation
# ---------------------------------------------------------------------------
#
# Some weaker open-weight models on OpenRouter (notably Google Gemma 4)
# do not reliably follow the JSON-only-output instruction in singlepass
# mode. They sometimes return prose refusals ("I cannot answer
# because ...") instead of structured JSON, which crashes our parser
# and is recorded as an infra error.
#
# The default ``SINGLEPASS_SYSTEM_PROMPT`` in ``demo.py`` is short
# (~430 chars, no concrete examples) — fine for the strong models
# (Gemini, GPT-5, Claude, Qwen3.5, Grok, Gemini-Robotics-ER) which all
# comply, but too sparse for Gemma. We therefore append a small set of
# concrete JSON examples for Gemma ONLY. Every other model sees the
# unmodified prompt so their prior results remain bit-for-bit
# reproducible.
#
# Used only by the singlepass driver (``run_singlepass`` in demo.py).
# Agentic and conversational modes are left unchanged because their
# canonical system prompts already contain rich examples and we have
# not observed the same JSON-refusal failure mode there.

GEMMA_SINGLEPASS_REINFORCEMENT = """

== CRITICAL: OUTPUT FORMAT REMINDER ==
You MUST respond with EXACTLY ONE JSON object and NOTHING else.
NO prose. NO markdown. NO code fences. NO explanations outside the JSON.
Even when uncertain, ALWAYS return valid JSON — never refuse, never apologise.

Concrete examples of the only acceptable response shapes:
- counting / interactive_counting / under_object:
  {"answer": "C", "reasoning": "I count 3 red bowls in the scene."}
- existence (when answer is "yes", include a point):
  {"answer": "A", "point": [340, 520], "reasoning": "Turquoise bowl visible at center-right."}
- existence (when answer is "no"):
  {"answer": "B", "reasoning": "No turquoise bowl is visible anywhere on the table."}
- same_attribute:
  {"answer": "A", "reasoning": "Both A and B appear red."}
- relative_size (always include a ratio):
  {"answer": "A", "ratio": 2.5, "reasoning": "A is roughly 2.5x larger than B."}

If A/B coordinates appear blank like '[ ,  ]', the object is occluded
in this view — make your best guess from what you can see; do NOT
refuse to answer.
""".rstrip() + "\n"


def augment_singlepass_system_prompt(system_prompt: str, model_name: str) -> str:
    """Return the singlepass ``system_prompt`` with model-specific additions.

    Currently only Gemma 4 (the ``google/gemma-`` OpenRouter family)
    receives an addition — its weaker JSON-formatting compliance
    benefits from explicit examples and a "never refuse" instruction.
    Every other model is returned unchanged.

    Called once per singlepass episode in ``demo.run_singlepass``.
    Agentic and conversational drivers do NOT call this — their
    canonical prompts already contain plenty of JSON examples.
    """
    m = (model_name or "").lower()
    if m.startswith("google/gemma-"):
        return system_prompt + GEMMA_SINGLEPASS_REINFORCEMENT
    return system_prompt

# Bounded retry for transient API failures (5xx, connection resets, timeouts).
# Gives a total max wait of ~60s before giving up and propagating the error
# (which our caller converts into a per-episode crash record).
_API_MAX_RETRIES = 4
_API_BASE_DELAY = 2.0  # seconds; doubles each retry + jitter


class RateLimitError(RuntimeError):
    """Raised when a provider responds with HTTP 429 (rate-limit / quota).

    Separate from the generic ``RuntimeError`` so the episode loop in
    ``demo.py`` can apply a long sleep-and-retry policy (2 min / 5 min /
    10 min) rather than simply recording the episode as crashed.
    """
    pass


def _is_transient_api_error(exc: Exception) -> bool:
    """Decide whether an API error is worth retrying."""
    msg = str(exc).lower()
    # requests/urllib3/connection problems
    transient_markers = (
        "timeout", "timed out", "connection reset", "connection aborted",
        "connection termination", "remote disconnected", "upstream connect",
        "upstream disconnect", "bad gateway", "service unavailable",
        "gateway timeout", "temporarily unavailable",
    )
    if any(m in msg for m in transient_markers):
        return True
    # HTTP 5xx from our own raise in request_nvidia
    for code in (" 500", " 502", " 503", " 504", " 429"):
        if code in msg:
            return True
    return False


# Long-sleep schedule for HTTP 429 (rate-limit / quota) responses.
# First trip waits 2 min, then 5 min, then 10 min — after a fourth failure
# we give up and propagate ``RateLimitError`` so the episode loop can
# record the crash and move on.
_RATE_LIMIT_WAIT_SECONDS = (120, 300, 600)


def _check_pause_file() -> None:
    """Block until the shared pause file (if any) expires.

    Used by demo_parallel.py: when ANY worker hits a rate limit, it writes
    a pause file with a resume timestamp.  All workers check this before
    each API call and sleep if the file exists and hasn't expired yet.
    """
    pause_path = os.environ.get("AGENTIC_MQA_PAUSE_FILE", "")
    if not pause_path:
        return  # No parallel coordination — single-worker mode
    while os.path.exists(pause_path):
        try:
            with open(pause_path, "r") as f:
                resume_at = float(f.read().strip())
            remaining = resume_at - time.time()
            if remaining <= 0:
                # Expired — remove and proceed
                try:
                    os.remove(pause_path)
                except FileNotFoundError:
                    pass
                return
            mins = remaining / 60
            print(f"  [pause] Rate-limit pause active — "
                  f"sleeping {mins:.1f} min until resume...")
            time.sleep(min(remaining, 30.0))  # re-check every 30s
        except (ValueError, OSError):
            # Corrupt/missing file — remove and proceed
            try:
                os.remove(pause_path)
            except FileNotFoundError:
                pass
            return


def _write_pause_file(duration_seconds: float) -> None:
    """Write a pause file that tells all workers to sleep."""
    pause_path = os.environ.get("AGENTIC_MQA_PAUSE_FILE", "")
    if not pause_path:
        return
    resume_at = time.time() + duration_seconds
    try:
        with open(pause_path, "w") as f:
            f.write(str(resume_at))
        print(f"  [pause] Wrote pause file ({duration_seconds/60:.0f} min): "
              f"{pause_path}")
    except OSError:
        pass


def _retry_api_call(fn: Callable[[], str], label: str) -> str:
    """Call fn() with bounded exponential backoff on transient errors.

    Two separate retry policies:
      1. Generic transient errors (5xx, connection drops, timeouts):
         ``_API_MAX_RETRIES`` quick attempts with exponential backoff
         starting at ``_API_BASE_DELAY``.  Total wait ≲ 60 s.
      2. HTTP 429 (``RateLimitError``): long sleeps of 2 / 5 / 10 min
         (see ``_RATE_LIMIT_WAIT_SECONDS``).  After the third wait-and-
         retry cycle fails, the error is re-raised so the caller can
         decide what to do (the episode loop records the crash and
         advances to the next episode).

    If ``AGENTIC_MQA_PAUSE_FILE`` is set (parallel mode), checks the
    shared pause file before each attempt and writes it on rate-limit.
    """
    last_exc: Exception | None = None
    rate_limit_attempt = 0
    quick_attempt = 0
    while True:
        _check_pause_file()  # block if another worker triggered a pause
        try:
            return fn()
        except RateLimitError as e:
            last_exc = e
            if rate_limit_attempt >= len(_RATE_LIMIT_WAIT_SECONDS):
                print(f"  [{label}] RATE LIMIT persisted after "
                      f"{rate_limit_attempt} long waits — giving up.")
                raise
            wait = _RATE_LIMIT_WAIT_SECONDS[rate_limit_attempt]
            _write_pause_file(wait)  # signal all workers to pause
            mins = wait // 60
            print(f"  [{label}] RATE LIMIT (HTTP 429) — "
                  f"sleeping {mins} minute{'s' if mins != 1 else ''} "
                  f"(attempt {rate_limit_attempt + 1}/"
                  f"{len(_RATE_LIMIT_WAIT_SECONDS)}): "
                  f"{str(e)[:200]}")
            time.sleep(wait)
            rate_limit_attempt += 1
        except Exception as e:
            last_exc = e
            msg = str(e).lower()
            # Backends other than NVIDIA don't wrap 429s in our custom
            # RateLimitError; detect by status-code substring and route
            # through the long-sleep path so the policy is uniform.
            if (" 429" in msg or "rate limit" in msg
                    or "rate-limit" in msg or "quota" in msg):
                if rate_limit_attempt >= len(_RATE_LIMIT_WAIT_SECONDS):
                    print(f"  [{label}] RATE LIMIT persisted after "
                          f"{rate_limit_attempt} long waits — giving up.")
                    raise
                wait = _RATE_LIMIT_WAIT_SECONDS[rate_limit_attempt]
                mins = wait // 60
                print(f"  [{label}] RATE LIMIT detected in error text — "
                      f"sleeping {mins} minute{'s' if mins != 1 else ''} "
                      f"(attempt {rate_limit_attempt + 1}/"
                      f"{len(_RATE_LIMIT_WAIT_SECONDS)}): "
                      f"{str(e)[:200]}")
                time.sleep(wait)
                rate_limit_attempt += 1
                continue
            if (quick_attempt >= _API_MAX_RETRIES
                    or not _is_transient_api_error(e)):
                raise
            wait = _API_BASE_DELAY * (2 ** quick_attempt) + random.uniform(0, 1.0)
            print(f"  [{label}] transient error (attempt {quick_attempt + 1}/"
                  f"{_API_MAX_RETRIES + 1}), retrying in {wait:.1f}s: "
                  f"{str(e)[:200]}")
            time.sleep(wait)
            quick_attempt += 1


# ---------------------------------------------------------------------------
# Backend: Google Gemini
# ---------------------------------------------------------------------------

def request_gemini(
    images: List[np.ndarray],
    prompt: str,
    system_prompt: str,
    temp: float = 0.0,
    n_tokens: int = 8192,
    model_name: str = "gemini-3.1-pro-preview",
    disable_thinking: bool = False,
    extra_messages: List[dict] = None,
) -> str:
    """Send a request to the Google Gemini API (requires GOOGLE_API_KEY).

    ``disable_thinking`` (Gemini 2.5+ / 3.x only) sets the thinking
    budget to 0, so every token in ``max_output_tokens`` goes to the
    visible reply.  Use for short-structured-output calls like the
    pointer query where reasoning is not needed.

    ``extra_messages`` — optional list of unified-format
    ``{"role", "text", "images"}`` dicts inserted between the system
    prompt and the new user query. Used by the few-shot in-context-
    learning experiment to inject a successful trajectory before the
    real query.
    """
    if not _GEMINI_AVAILABLE:
        raise RuntimeError(
            "google-genai package is not installed.  Run: pip install google-genai"
        )
    client = genai.Client(http_options={"api_version": "v1alpha"})

    # Gemini Robotics-ER preview rejects ``system_instruction`` (per
    # google's ``gemini_robotics_er.ipynb`` cookbook).  For that family
    # we fold the system prompt into the user-text part instead.
    is_robotics_er = "robotics-er" in (model_name or "").lower()
    user_text = prompt
    if is_robotics_er and system_prompt and system_prompt.strip():
        user_text = f"{system_prompt}\n\n{prompt}"

    contents = []
    if extra_messages:
        from few_shot import to_gemini_contents
        contents.extend(to_gemini_contents(extra_messages, genai_types))

    parts = []
    for img_arr in images:
        pil_img = Image.fromarray(img_arr)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        parts.append(
            genai_types.Part(
                inline_data=genai_types.Blob(mime_type="image/jpeg", data=buf.getvalue()),
            )
        )
    parts.append(genai_types.Part(text=user_text))
    contents.append(genai_types.Content(role="user", parts=parts))

    cfg_kwargs = dict(
        temperature=temp,
        max_output_tokens=n_tokens,
    )
    # Only attach system_instruction for vanilla Gemini; Robotics-ER
    # rejects it (we already folded it into the user text above).
    if not is_robotics_er:
        cfg_kwargs["system_instruction"] = system_prompt
    if disable_thinking:
        try:
            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_budget=0)
        except Exception:
            # SDK too old — fall through without the kwarg; the model
            # will still answer, just with thinking enabled by default.
            pass

    def _do_request() -> str:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=genai_types.GenerateContentConfig(**cfg_kwargs),
        )
        if response.text is not None:
            return response.text
        text_parts = []
        for candidate in response.candidates:
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        text_parts.append(part.text)
        return "".join(text_parts)

    return _retry_api_call(_do_request, label=f"Gemini:{model_name}")


# ---------------------------------------------------------------------------
# Backend: NVIDIA inference API (OpenAI-compatible)
# ---------------------------------------------------------------------------

def request_nvidia(
    images: List[np.ndarray],
    prompt: str,
    system_prompt: str,
    model_name: str = VLM_MODEL_NAME,
    temp: float = 0.0,
    n_tokens: int = 8192,
    disable_thinking: bool = False,
    extra_messages: List[dict] = None,
) -> str:
    """Send a request to the NVIDIA inference API (requires NV_API_KEY).

    ``disable_thinking`` — for reasoning-enabled models (Claude 4.x,
    Gemini 2.5/3.x, GPT-5/o-series on this gateway) ask the provider to
    skip the hidden chain-of-thought.  Used by the pointer backend where
    reasoning tokens just eat into ``max_tokens`` without helping.

    ``extra_messages`` — optional list of unified-format
    ``{"role", "text", "images"}`` dicts inserted between the system
    prompt and the new user query. Used by the few-shot in-context-
    learning experiment.
    """
    import requests as _requests

    api_key = os.environ.get("NV_API_KEY", "")
    if not api_key:
        raise RuntimeError("NV_API_KEY environment variable not set.")

    content = []
    for img in images:
        b64 = encode_image_to_base64(img)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    content.append({"type": "text", "text": prompt})

    # Few-shot exemplar messages (unified format → OpenAI format)
    fewshot_msgs: List[dict] = []
    if extra_messages:
        from few_shot import to_openai_messages
        fewshot_msgs = to_openai_messages(
            extra_messages, encode_image_to_base64)

    # Some models on the NVIDIA endpoint reject the `temperature` field
    # entirely — notably Claude Opus 4.7 on AWS Bedrock (returns
    # HTTP 400: "`temperature` is deprecated for this model.").
    # For those, omit the field.  Everything else gets the usual
    # per-family adjustments.
    model_lower = model_name.lower()
    temperature_unsupported = (
        "opus-4" in model_lower
        or "opus4" in model_lower
        or "sonnet-4" in model_lower
        or "haiku-4" in model_lower
        or "claude-4" in model_lower
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            *fewshot_msgs,
            {"role": "user", "content": content},
        ],
        "max_tokens": n_tokens,
    }
    if not temperature_unsupported:
        actual_temp = temp
        if "gemini" in model_lower:
            actual_temp = max(temp, 0.1)
        elif "claude" in model_lower and temp == 0:
            actual_temp = 0.01
        payload["temperature"] = actual_temp

    # Disable hidden reasoning tokens on reasoning-capable models so
    # ``max_tokens`` isn't consumed by internal thought.  The right
    # field name differs per provider; send all the common variants — the
    # Bedrock / NVIDIA gateway silently drops unknown fields.
    if disable_thinking:
        # Anthropic (Claude 4.x on Bedrock) uses ``thinking.type``.
        if "claude" in model_lower:
            payload["thinking"] = {"type": "disabled"}
        # Gemini 2.5/3.x via Vertex / NVIDIA — ``thinking_config``.
        if "gemini" in model_lower:
            payload["thinking_config"] = {"thinking_budget": 0}
            payload["thinkingBudget"] = 0
        # OpenAI o-series / GPT-5 reasoning models — ``reasoning_effort``.
        if any(k in model_lower for k in (
                "o1", "o3", "o4", "gpt-5", "gpt5")):
            payload["reasoning_effort"] = "none"
        # Generic catch-all — only for models known to accept it.
        # Qwen and OpenAI models on the NVIDIA gateway reject unknown fields.
        if not any(k in model_lower for k in (
                "qwen", "openai", "gpt-", "o1", "o3", "o4")):
            payload["reasoning"] = {"effort": "minimal"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _do_request() -> str:
        resp = _requests.post(
            f"{NVIDIA_API_BASE_URL}/chat/completions",
            headers=headers, json=payload, timeout=120,
        )
        if resp.status_code != 200:
            err_msg = (
                f"NVIDIA API error {resp.status_code} for model '{model_name}': "
                f"{resp.text[:500]}"
            )
            if resp.status_code == 429:
                raise RateLimitError(err_msg)
            raise RuntimeError(err_msg)
        data = resp.json()
        try:
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            # Reasoning models (e.g. Qwen3) may put output in
            # ``reasoning_content`` when the token budget is exhausted
            # before producing visible content.  Fall back gracefully.
            if not content and msg.get("reasoning_content"):
                content = msg["reasoning_content"]
            return content
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected response structure: {str(data)[:500]}")

    return _retry_api_call(_do_request, label=f"NVIDIA:{model_name}")


# ---------------------------------------------------------------------------
# Backend: xAI (Grok)
# ---------------------------------------------------------------------------

def request_xai(
    images: List[np.ndarray],
    prompt: str,
    system_prompt: str,
    model_name: str = "grok-4.3",
    temp: float = 0.0,
    n_tokens: int = 8192,
    disable_thinking: bool = False,
    extra_messages: List[dict] = None,
) -> str:
    """Send a request to xAI's Grok API (requires ``XAI_API_KEY``).

    Used for any model name starting with ``grok-`` (e.g. ``grok-4.3``,
    ``grok-4.20-0309-reasoning``). Speaks the OpenAI-compatible
    chat-completion schema, mirroring ``request_nvidia``.

    Per the xAI cookbook, ``image_url.detail = "high"`` is recommended
    for grounding tasks; we send that on every image.

    ``disable_thinking`` is currently a no-op for Grok (the
    ``-reasoning`` variants always reason; the non-reasoning variants
    never do).
    """
    import requests as _requests

    api_key = os.environ.get("XAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("XAI_API_KEY environment variable not set.")

    content = []
    for img in images:
        b64 = encode_image_to_base64(img)
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}",
                "detail": "high",
            },
        })
    content.append({"type": "text", "text": prompt})

    fewshot_msgs: List[dict] = []
    if extra_messages:
        from few_shot import to_openai_messages
        fewshot_msgs = to_openai_messages(extra_messages, encode_image_to_base64)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            *fewshot_msgs,
            {"role": "user", "content": content},
        ],
        "max_tokens": n_tokens,
        # xAI clamp: most models accept 0 cleanly. Non-reasoning Grok
        # variants are deterministic at temperature=0; reasoning
        # variants ignore the field entirely.
        "temperature": temp,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _do_request() -> str:
        resp = _requests.post(
            XAI_API_URL, headers=headers, json=payload, timeout=180,
        )
        if resp.status_code != 200:
            err_msg = (
                f"xAI API error {resp.status_code} for model "
                f"'{model_name}': {resp.text[:500]}"
            )
            if resp.status_code == 429:
                raise RateLimitError(err_msg)
            raise RuntimeError(err_msg)
        data = resp.json()
        try:
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
            if not text and msg.get("reasoning_content"):
                text = msg["reasoning_content"]
            return text
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected response structure: {str(data)[:500]}")

    return _retry_api_call(_do_request, label=f"xAI:{model_name}")


# ---------------------------------------------------------------------------
# Backend: OpenRouter (Qwen3-VL, Gemma 4, etc.)
# ---------------------------------------------------------------------------

def request_openrouter(
    images: List[np.ndarray],
    prompt: str,
    system_prompt: str,
    model_name: str,
    temp: float = 0.0,
    n_tokens: int = 8192,
    disable_thinking: bool = False,
    extra_messages: List[dict] = None,
) -> str:
    """Send a request to OpenRouter (requires ``OPENROUTER_API_KEY``).

    OpenRouter is a unified gateway hosting ~100 third-party models
    behind an OpenAI-compatible chat-completion schema. We use it for
    models that aren't on the NVIDIA gateway:

      * ``qwen/qwen3-vl-235b-a22b-instruct``  — large Qwen 3 VL.
      * ``google/gemma-4-31b-it``             — Google Gemma 4 31B.

    Routing in ``call_model`` keys on the ``qwen/`` and
    ``google/gemma-`` prefixes, but you can pass any OpenRouter model
    string directly here.

    ``disable_thinking`` is a no-op (most OpenRouter routes either
    don't expose a reasoning toggle or expose them via per-model
    ``chat_template_kwargs`` — out of scope for this generic helper).
    """
    import requests as _requests

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set.")

    content = []
    for img in images:
        b64 = encode_image_to_base64(img)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    content.append({"type": "text", "text": prompt})

    fewshot_msgs: List[dict] = []
    if extra_messages:
        from few_shot import to_openai_messages
        fewshot_msgs = to_openai_messages(extra_messages, encode_image_to_base64)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            *fewshot_msgs,
            {"role": "user", "content": content},
        ],
        "max_tokens": n_tokens,
        # OpenRouter passes temperature through to the upstream provider.
        # Qwen3 thinking on OpenRouter behaves better at temp 0.6 (the
        # default in run_qwen.py); Gemma 4 wants 0.0. Caller decides.
        "temperature": temp,
    }
    # Optional OpenRouter analytics headers (purely informational; the
    # API works without them, but they help OpenRouter's per-app rate
    # limits and dashboards surface our traffic correctly).
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/vineet2104/Agentic_MQA",
        "X-Title": "Agentic-MQA",
    }

    def _do_request() -> str:
        resp = _requests.post(
            OPENROUTER_API_URL, headers=headers, json=payload, timeout=180,
        )
        if resp.status_code != 200:
            err_msg = (
                f"OpenRouter API error {resp.status_code} for model "
                f"'{model_name}': {resp.text[:500]}"
            )
            if resp.status_code == 429:
                raise RateLimitError(err_msg)
            raise RuntimeError(err_msg)
        data = resp.json()
        try:
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
            if not text and msg.get("reasoning_content"):
                text = msg["reasoning_content"]
            return text
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected response structure: {str(data)[:500]}")

    return _retry_api_call(_do_request, label=f"OpenRouter:{model_name}")


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def call_model(
    images: List[np.ndarray],
    prompt: str,
    system_prompt: str,
    model_name: str,
    temp: float = 0.0,
    n_tokens: int = 8192,
    disable_thinking: bool = False,
    extra_messages: List[dict] = None,
) -> str:
    """Route to the appropriate backend based on model name prefix.

    Routing:
        "gemini-*"                                              → Google Gemini API   (GOOGLE_API_KEY)
        "azure/*" | "gcp/*" | "aws/*" | "nvidia/*" | "openai/*" → NVIDIA API           (NV_API_KEY)
        "grok-*"                                                → xAI API              (XAI_API_KEY)
        "qwen/*" | "google/gemma-*"                             → OpenRouter API       (OPENROUTER_API_KEY)
        anything else                                           → OpenAI direct API    (OPENAI_API_KEY)

    The ``aws/*`` prefix covers Claude models served via NVIDIA's AWS
    Bedrock passthrough — e.g. ``aws/anthropic/bedrock-claude-opus-4-7``.

    The ``openai/*`` prefix covers OpenAI models served via the NVIDIA
    inference gateway — e.g. ``openai/openai/gpt-5.4``.  This is
    DIFFERENT from a plain ``gpt-...`` model name, which routes to
    OpenAI's direct API and uses ``OPENAI_API_KEY``.

    The ``gemini-robotics-er-*`` model is also routed through
    ``request_gemini`` (matches the ``gemini-`` prefix).  The Google
    GenAI SDK accepts the Robotics-ER preview model name natively;
    no extra configuration is required at the routing layer.

    ``disable_thinking`` — request that the provider skip hidden reasoning
    tokens for this call.  Honoured by:
      * ``request_gemini``  — ``ThinkingConfig(thinking_budget=0)``.
      * ``request_nvidia``  — per-family fields (``thinking``,
        ``thinking_config``, ``reasoning_effort``) plus a generic
        ``reasoning: {effort: "minimal"}`` catch-all.
      * ``request_gpt``     — ``reasoning_effort: "minimal"`` for
        reasoning-capable models (o1, o3, o4, GPT-5.x); silently
        ignored for non-reasoning models like gpt-4o.
      * ``request_xai`` / ``request_openrouter`` — currently no-op
        (Grok variants are fixed-policy; OpenRouter exposes thinking
        toggles only through model-specific ``chat_template_kwargs``).
    Main agent calls should leave this ``False`` (default) so the model
    can reason normally; it only makes sense for short structured-
    output calls like the pointer query.
    """
    if model_name.startswith("gemini"):
        return request_gemini(
            images, prompt, system_prompt, temp, n_tokens, model_name,
            disable_thinking=disable_thinking,
            extra_messages=extra_messages)
    elif (model_name.startswith("azure/")
          or model_name.startswith("gcp/")
          or model_name.startswith("aws/")
          or model_name.startswith("nvidia/")
          or model_name.startswith("openai/")):
        return request_nvidia(
            images, prompt, system_prompt, model_name, temp, n_tokens,
            disable_thinking=disable_thinking,
            extra_messages=extra_messages)
    elif model_name.startswith("grok-"):
        return request_xai(
            images, prompt, system_prompt, model_name, temp, n_tokens,
            disable_thinking=disable_thinking,
            extra_messages=extra_messages)
    elif (model_name.startswith("qwen/")
          or model_name.startswith("google/gemma-")):
        return request_openrouter(
            images, prompt, system_prompt, model_name, temp, n_tokens,
            disable_thinking=disable_thinking,
            extra_messages=extra_messages)
    else:
        # Direct OpenAI path — GPT-5 / o-series reasoning models honour
        # ``disable_thinking`` via the ``reasoning_effort`` field;
        # non-reasoning models (e.g. gpt-4o) ignore it.  GPT-5 also
        # rejects ``temperature``, handled inside ``compose_payload``.
        # Few-shot ``extra_messages`` not yet supported on this path
        # (request_gpt's compose_payload uses a different in_context
        # mechanism). Warn and drop if attempted.
        if extra_messages:
            print("  ⚠ few-shot extra_messages ignored on direct-OpenAI "
                  "path (use a 'gcp/'/'azure/'/'gemini-' model).")
        return request_gpt(
            images, prompt, system_prompt, model_name=model_name,
            temp=temp, n_tokens=n_tokens,
            disable_thinking=disable_thinking,
        )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def parse_vlm_response(response_text: str) -> dict:
    """Parse the VLM's JSON response, extracting the **first** valid JSON object.

    Handles:
      - Markdown code fences (```json ... ```)
      - Multiple JSON objects on separate lines (takes the first)
      - Nested braces within a single object

    Recognized fields (all optional except ``tool``):
      - tool, reasoning, object_name, object_id, direction, answer, point, ratio
      - plan: stepwise plan (working memory, carried forward between turns)
      - belief: current hypothesis about the answer (working memory)

    Returns a dict with at least ``{"tool": "..."}``, or ``{"tool": "error"}``
    on parse failure.
    """
    text = response_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    # Try parsing the full text first (ideal case: single JSON object)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Extract the first balanced {...} from the text.
    # This handles cases where the VLM outputs multiple JSON objects
    # (e.g. a multi-step plan) — we only want the first action.
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        pass
                    break

    # Truncation-repair fallback: the response starts like a JSON
    # object but was cut off mid-string (e.g. the token budget was
    # exhausted after ``"reasoning": "Object A at [414, 602] is...``).
    # Walk backwards from the end, close any open string, close any
    # open array, and close open braces.  If that parses, we still
    # have enough to dispatch a tool.
    if start != -1:
        snippet = text[start:]
        repaired = _repair_truncated_json(snippet)
        if repaired is not None:
            try:
                parsed = json.loads(repaired)
                if isinstance(parsed, dict):
                    parsed["_truncated_and_repaired"] = True
                    return parsed
            except json.JSONDecodeError:
                pass

    return {"tool": "error", "raw_response": response_text}


def _repair_truncated_json(snippet):
    # type: (str) -> "str | None"
    """Best-effort repair for a JSON object truncated mid-stream.

    Closes any dangling string, drops a trailing partial key/value, and
    appends the right number of ``]``/``}`` to balance brackets.
    Returns ``None`` if the snippet can't even plausibly be a JSON
    object start.
    """
    if not snippet or snippet[0] != "{":
        return None

    # Scan the string, tracking whether we're inside a quoted string and
    # tracking the bracket stack.
    in_string = False
    escape = False
    stack: list[str] = []
    last_complete_pair_end = -1   # index after the last full key:value pair
    last_comma = -1

    i = 0
    while i < len(snippet):
        ch = snippet[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if stack:
                    stack.pop()
                if not stack:
                    # Outermost object closed — nothing to repair.
                    return snippet[: i + 1]
            elif ch == "," and len(stack) == 1:
                last_comma = i
                last_complete_pair_end = i
        i += 1

    repaired = snippet
    if in_string:
        # Close the dangling string so the next cleanup step works.
        repaired = repaired + '"'

    # If we were mid-way through a key:value pair, drop it: find the last
    # comma at the outermost level and truncate there.
    if last_comma > 0:
        # Check whether the tail after last_comma contains a ':' (=> a
        # value) — if not we're inside a key with no value yet, so drop.
        tail = repaired[last_comma + 1:]
        if ":" not in tail or tail.count('"') % 2 != 0:
            repaired = repaired[:last_comma]

    # Close any remaining open containers in reverse order.
    closers = {"{": "}", "[": "]"}
    for opener in reversed(stack):
        repaired += closers[opener]

    return repaired


def call_vlm(
    images: List[np.ndarray],
    user_prompt: str,
    system_prompt: str,
    model_name: str = VLM_MODEL_NAME,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    extra_messages: List[dict] = None,
) -> dict:
    """Call a VLM and parse its JSON response in one step.

    ``extra_messages`` — optional list of unified-format
    ``{"role", "text", "images"}`` dicts inserted between the system
    prompt and the new user query (few-shot in-context exemplars).
    """
    response_text = call_model(
        images=images, prompt=user_prompt, system_prompt=system_prompt,
        model_name=model_name, temp=temperature, n_tokens=max_tokens,
        extra_messages=extra_messages,
    )
    return parse_vlm_response(response_text)
