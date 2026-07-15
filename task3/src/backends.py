"""
Image-generation backend (the black box everything wraps around).

Uses OpenRouter with Nano Banana 2 (google/gemini-3.1-flash-image) by default;
select another model with the IMAGE_MODEL env var (see openrouter_client.IMAGE_MODELS).
"""
from __future__ import annotations
from pathlib import Path
from openrouter_client import generate_image

BACKEND = "openrouter"   # kept for run labels / chart titles


def generate(prompt: str, ref_images: list[str],
             out_path: str | Path | None = None) -> bytes:
    """Generate one photoshoot image from the reference images. Returns raw bytes
    and optionally writes them to out_path."""
    return generate_image(prompt, ref_images=ref_images, out_path=out_path)
