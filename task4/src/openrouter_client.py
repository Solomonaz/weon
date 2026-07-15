"""
Thin OpenRouter client for the WEON model-consistency exploration.

Two capabilities we need around the black-box model:
  1. chat_vision(...)  -> text out, image(s) in   (free-tier VLM: describe / judge)
  2. generate_image(...) -> image out             (paid: the actual photoshoot model)

Everything is OpenAI-compatible, so we just POST to /chat/completions.
Image-generation models return the image(s) as base64 data-URLs in
message.images[].image_url.url  (OpenRouter convention).
"""
from __future__ import annotations
import os, base64, mimetypes, time, json, io
from pathlib import Path
from typing import Optional
import requests
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- default model ids (override per-call) --------------------------------
# Vision model for description / judging. Cheap paid Gemini Flash (reliable,
# no rate-limit walls). The first is default; the rest are fallbacks.
VLM_MODEL_FREE = "google/gemini-2.5-flash"          # name kept for import compat
VLM_FALLBACKS = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-flash-lite",
    "google/gemini-3.1-flash",
]
# Paid image model for the real generations. Nano Banana 2 is the workhorse:
# character consistency + multi-image composition + iterative editing, Flash
# speed, ~sub-cent/img. Override with IMAGE_MODEL env var to run a bake-off.
IMAGE_MODELS = {
    "nb2":      "google/gemini-3.1-flash-image",       # primary (Nano Banana 2)
    "nb2_lite": "google/gemini-3.1-flash-lite-image",  # cheap best-of-N sampler
    "nb_pro":   "google/gemini-3-pro-image",           # identity ceiling / hero
    "nb1":      "google/gemini-2.5-flash-image",        # older Nano Banana
    "gpt":      "openai/gpt-image-1",                   # cross-family comparison
}
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", IMAGE_MODELS["nb2"])


class OpenRouterError(RuntimeError):
    pass


def _headers() -> dict:
    if not API_KEY:
        raise OpenRouterError("OPENROUTER_API_KEY not set (put it in .env)")
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        # Optional attribution headers OpenRouter likes:
        "HTTP-Referer": "https://weon.ai",
        "X-Title": "weon-model-consistency",
    }


def image_to_data_url(path: str | Path, max_side: int = 1024, quality: int = 88) -> str:
    """
    Encode a local image as a JPEG data-URL, downscaled so the longest side is
    <= max_side. The raw test images are 3500-4800px / 15MB, which blows past the
    request-body limit of free models (HTTP 413) and wastes tokens on paid ones.
    Downscaling to ~1024px keeps faces legible while staying small.
    """
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def _content_block_image(path_or_url: str, max_side: int = 1024) -> dict:
    if str(path_or_url).startswith(("http://", "https://", "data:")):
        url = str(path_or_url)
    else:
        url = image_to_data_url(path_or_url, max_side=max_side)
    return {"type": "image_url", "image_url": {"url": url}}


def _post(payload: dict, retries: int = 3, timeout: int = 180) -> dict:
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(BASE_URL, headers=_headers(),
                              data=json.dumps(payload), timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:500]}"
            # 429 / 5xx -> back off and retry
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 * (attempt + 1))
                continue
            raise OpenRouterError(last)
        except requests.RequestException as e:
            last = str(e)
            time.sleep(2 * (attempt + 1))
    raise OpenRouterError(f"request failed after {retries} tries: {last}")


# --------------------------------------------------------------------------
def chat_vision(prompt: str,
                images: Optional[list[str]] = None,
                model: str = VLM_MODEL_FREE,
                system: Optional[str] = None,
                temperature: float = 0.2,
                max_tokens: int = 1024,
                max_side: int = 1024) -> str:
    """Text-out call with optional image inputs. Returns the reply text."""
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img in (images or []):
        content.append(_content_block_image(img, max_side=max_side))
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})

    # Try the requested model, then fall back through the free list on
    # rate-limit / provider errors so a busy free endpoint doesn't block us.
    tried = []
    candidates = [model] + [m for m in VLM_FALLBACKS if m != model]
    last_err = None
    for mdl in candidates:
        payload = {"model": mdl, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            resp = _post(payload, retries=2)
            return resp["choices"][0]["message"]["content"]
        except (OpenRouterError, KeyError) as e:
            last_err = e
            tried.append(mdl)
            continue
    raise OpenRouterError(f"all VLM models failed {tried}: {last_err}")


def generate_image(prompt: str,
                   ref_images: Optional[list[str]] = None,
                   model: str = IMAGE_MODEL,
                   out_path: Optional[str | Path] = None,
                   temperature: float = 0.7,
                   max_side: int = 1280) -> bytes:
    """
    Image-out call. `ref_images` are reference photos (model/env/garment).
    Returns raw PNG/JPEG bytes and (optionally) writes them to out_path.
    """
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img in (ref_images or []):
        content.append(_content_block_image(img, max_side=max_side))
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["image", "text"],   # ask for an image back
        "temperature": temperature,
    }
    # Nano Banana occasionally returns text-only (no image). It's stochastic,
    # so re-asking a couple of times almost always yields an image.
    imgs = []
    for attempt in range(3):
        resp = _post(payload)
        msg = resp["choices"][0]["message"]
        imgs = msg.get("images") or []
        if imgs:
            break
    if not imgs:
        raise OpenRouterError(
            "no image returned after 3 tries; text was: "
            + str(msg.get("content"))[:300])
    data_url = imgs[0]["image_url"]["url"]
    b64 = data_url.split(",", 1)[1]
    raw = base64.b64decode(b64)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(raw)
    return raw
