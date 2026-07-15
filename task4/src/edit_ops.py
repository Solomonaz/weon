"""
Task 4 — core edit operations around the black-box editor.

edit_image(img, instruction)      one instruction-based edit via Nano Banana 2
change_mask(before, after)        boolean mask of the region the edit actually changed
composite_preserve(before, after) paste ORIGINAL pixels back everywhere unchanged
                                  (the mechanism behind the diff-compositing strategy)

Reuses the Task 3 OpenRouter client (../src/openrouter_client.py) — Nano Banana 2
edits an image when you pass the image as the reference and the instruction as the
prompt. All images are normalised to WORK_SIZE so masks/metrics line up.
"""
from __future__ import annotations
import os, sys, io
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

# task4/src is self-contained: ensure it's importable, then load the black-box client
sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import generate_image

# canonical working resolution (keeps the 1536x2752 aspect ~0.558); every image
# is resized to this so diff masks and metrics are pixel-aligned across the chain.
WORK_SIZE = (768, 1376)   # (w, h)


def load_work(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize(WORK_SIZE, Image.LANCZOS)


def _edit_prompt(instruction: str) -> str:
    # Plain instruction only — NO preservation wording. We isolate the pipeline
    # effect (diff-composite / re-base), not prompt engineering, so the baseline
    # and both strategies share this exact prompt.
    return (f"Apply this single edit to the provided image and return the full "
            f"edited image at the same framing: {instruction}")


def edit_image(img_path: str | Path, instruction: str,
               out_path: str | Path) -> str:
    """One black-box edit. Returns out_path (image normalised to WORK_SIZE)."""
    raw = generate_image(_edit_prompt(instruction), ref_images=[str(img_path)],
                         out_path=None, max_side=max(WORK_SIZE))
    im = Image.open(io.BytesIO(raw)).convert("RGB").resize(WORK_SIZE, Image.LANCZOS)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return str(out_path)


def change_mask(before: Image.Image, after: Image.Image,
                thresh: int = 18, dilate: int = 6) -> np.ndarray:
    """Boolean mask (H,W) of pixels the edit changed. Blur+threshold the abs diff,
    then dilate so we keep a safe margin around the real edit."""
    a = np.asarray(before.filter(ImageFilter.GaussianBlur(1.2)), np.int16)
    b = np.asarray(after.filter(ImageFilter.GaussianBlur(1.2)), np.int16)
    diff = np.abs(a - b).max(axis=2)            # per-pixel max channel diff
    m = diff > thresh
    if dilate > 0:                               # grow the mask (cheap dilation)
        mim = Image.fromarray((m * 255).astype(np.uint8))
        mim = mim.filter(ImageFilter.MaxFilter(dilate * 2 + 1))
        m = np.asarray(mim) > 127
    return m


def composite_preserve(before: Image.Image, after: Image.Image,
                       mask: np.ndarray, feather: int = 3) -> Image.Image:
    """Keep `after` inside the changed mask; restore `before` pixels elsewhere.
    Feather the mask edge to avoid hard seams."""
    m = Image.fromarray((mask * 255).astype(np.uint8))
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    alpha = np.asarray(m, np.float32)[..., None] / 255.0
    a = np.asarray(after, np.float32)
    b = np.asarray(before, np.float32)
    out = (alpha * a + (1 - alpha) * b).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out)
