import os
import numpy as np
import base64
import requests
from io import BytesIO
from typing import List, Union, Optional
from PIL import Image

# Get OpenAI API Key from environment variable (optional — not needed for Gemini)
openai_api_key = os.environ.get('OPENAI_API_KEY', '')

API_URL = "https://api.openai.com/v1/chat/completions"


def encode_image_to_base64(image) -> str:
    """
    Encodes an image into a base64-encoded string in JPEG format.

    Parameters:
        image (np.ndarray): The image to be encoded. This will be a string
        of the image path or a PIL image

    Returns:
        str: A base64-encoded string representing the image in JPEG format.
    """
    # Function to encode the image
    def _encode_image_from_file(image_path):
        # Function to encode the image
        with open(image_path, 'rb') as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    def _encode_image_from_pil(image):
        buffered = BytesIO()
        image.save(buffered, format='JPEG')
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    if isinstance(image, str):
        return _encode_image_from_file(image)
    elif isinstance(image, Image.Image):
        return _encode_image_from_pil(image)
    elif isinstance(image, np.ndarray):
        image_pil = Image.fromarray(image)
        return _encode_image_from_pil(image_pil)
    else:
        raise ValueError(f"Unknown option for image {type(image)}")


def prepare_prompt(
    images: List[Union[Image.Image, np.ndarray]],
    prompt: Optional[str] = None,
    in_context_examples: Optional[dict] = None
  ) -> dict:
  
  def _append_pair(current_prompt, images, text):
    # text first if given, then image.
    if text:
      current_prompt['content'].append({
          'type': 'text',
          'text': text
        })
    else:
      assert len(images) > 0, "Both images and text prompts are empty."

    for image in images:
      base64_image = encode_image_to_base64(image)
      current_prompt['content'].append({
              "type": "image_url",
              "image_url": {
                  "url": f"data:image/jpeg;base64,{base64_image}",
                  #"detail": "low"
          }
        })
    return current_prompt

  set_prompt = {
    'role': 'user',
    'content': []
  }

  # Include in-context examples if provided
  if in_context_examples:
    for example in in_context_examples:
      _append_pair(
        set_prompt, example['images'], example['prompt'])
      # interleave response
      set_prompt['content'].append({
          'type': 'text',
          'text': f"The answer should be: {example['response']}\n"
      })
    
  # add user prompt
  _append_pair(set_prompt, images, prompt)

  return set_prompt


# def prepare_prompt(
#         images: List[np.ndarray], 
#         prompt: Optional[str] = None, 
#         detail: str = "auto"
# ) -> dict:
#    # text prompt always goes first, then images prompt
#     set_user_prompt = {
#         "role": "user",
#         "content": []
#     }

#     if not text_prompt:
#       assert len(images) > 0, "Image and text prompts are both empty."
#     else:
#       set_user_prompt["content"].append({
#         "type": "text",
#         "text": prompt
#       })

#     # If there are no images, return a simple text prompt
#     if not images:
#         return set_user_prompt
    
#     # Otherwise, prepare prompt with images    
#     for image in images:
#         base64_image = encode_image_to_base64(image)
#         image_prompt = {
#             "type": "image_url",
#             "image_url": {
#                 "url": f"data:image/jpeg;base64,{base64_image}",
#                 "detail": detail
#             }
#         }
#         set_user_prompt["content"].append(image_prompt)
#     return set_user_prompt


def compose_payload(images: List[np.ndarray], prompt: str, system_prompt: str, detail: str, temperature: float, max_tokens: int, n: int, model_name: str = "gpt-5.4", return_logprobs: bool = False, in_context_examples: List[dict] = None, seed: Optional[int] = None, disable_thinking: bool = False) -> dict:
    # Prepare system message
    system_msg = {
                "role": "system",
                "content": system_prompt  # plain text, not a list
    }
    messages = [system_msg]
    # Prepare prompt message, potentially with in-context examples
    msg = prepare_prompt(
      images, prompt, in_context_examples)
    messages.append(msg)

    # OpenAI's reasoning families (o1, o3, o4, GPT-5, GPT-5.x) reject
    # the ``temperature`` field entirely and use ``max_completion_tokens``
    # (already what we send).  Detect the model family and strip the
    # unsupported field rather than triggering a 400 response.
    ml = (model_name or "").lower()
    is_reasoning = any(k in ml for k in (
        "o1", "o3", "o4", "gpt-5", "gpt5"))

    payload = {
        "model": model_name,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "n": n,
        "logprobs": return_logprobs,
    }
    if not is_reasoning:
        payload["temperature"] = temperature
    else:
        # Reasoning models accept ``reasoning_effort`` (enum: minimal |
        # low | medium | high).  When ``disable_thinking`` is set we ask
        # for "minimal" so the visible output isn't starved by hidden
        # chain-of-thought tokens.  Main-agent calls leave it unset so
        # the model reasons at its default effort.
        if disable_thinking:
            payload["reasoning_effort"] = "minimal"
    # reproducable output?
    if seed is not None:
      payload["seed"] = seed
    return payload


def _is_openai_direct_model(model_name: str) -> bool:
    """Check if model_name should go through OpenAI API directly."""
    if not model_name:
        return True
    # These prefixes route through call_model (NVIDIA/Gemini/xAI/etc.)
    for prefix in ("gcp/", "azure/", "aws/", "nvidia/", "openai/", "gemini", "grok-", "qwen/"):
        if model_name.startswith(prefix) or model_name.lower().startswith(prefix):
            return False
    return True


def request_gpt(images: Union[np.ndarray, List[np.ndarray]], prompt: str, system_prompt: str, detail: str = "auto", temp: float = 0.0, n_tokens: int = 8192, n: int = 1, return_logprobs: bool = False, in_context_examples: List[dict] = None, model_name: str = "gpt-5.4", seed: Optional[int] = None, disable_thinking: bool = False) -> str:
    # convert single image prompt to multiple for compatibility
    if not isinstance(images, List):
        assert isinstance(images, np.ndarray), "Provide either a numpy array, a PIL image, an image path string or a list of the above."
        images = [images]

    # Route non-OpenAI models through the project's unified call_model router
    if not _is_openai_direct_model(model_name):
        from models import call_model
        return call_model(
            images=images,
            prompt=prompt,
            system_prompt=system_prompt,
            model_name=model_name,
            temp=temp,
            n_tokens=n_tokens,
            disable_thinking=disable_thinking,
        )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {openai_api_key}"
    }
    
    payload = compose_payload(images=images, prompt=prompt, detail=detail, system_prompt=system_prompt, n=n, temperature=temp, max_tokens=n_tokens, return_logprobs=return_logprobs, in_context_examples=in_context_examples, model_name=model_name, disable_thinking=disable_thinking)
    response = requests.post(url=API_URL, headers=headers, json=payload).json()
    
    if 'error' in response:
        raise ValueError(response['error']['message'])

    response = [r['message']['content'] for r in response['choices']]
    response = response[0] if n == 1 else response

    return response

