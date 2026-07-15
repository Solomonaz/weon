"""
Task 4 — degradation metrics.

The task is metric-friendly: outside the intended edit, the output SHOULD match the
reference, so reference-based metrics apply directly. We measure each edited image
against the pristine ORIGINAL (iter_0):

  ssim(a, b)      structural similarity (1.0 = identical)   -> higher is better
  psnr(a, b)      peak signal-to-noise ratio (dB)           -> higher is better
  color_delta     mean CIEDE2000 over the frame             -> lower is better
  lpips(a, b)     perceptual distance (optional, needs torch)-> lower is better

Plus a fixed BACKGROUND-box variant: a region the edits never target, so any drop
there is *pure* unintended degradation (the cleanest signal for the curve).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from skimage.color import rgb2lab, deltaE_ciede2000

# a background box (fraction of W,H) that our edit instructions never touch
# (top strip — wall/sky above the model). x0,y0,x1,y1 in [0,1].
BG_BOX = (0.0, 0.0, 1.0, 0.12)


def _arr(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    return np.asarray(img.convert("RGB"))


def ssim(a, b) -> float:
    A, B = _arr(a), _arr(b)
    return float(structural_similarity(A, B, channel_axis=2))


def psnr(a, b) -> float:
    A, B = _arr(a), _arr(b)
    return float(peak_signal_noise_ratio(A, B))


def color_delta(a, b) -> float:
    A = rgb2lab(_arr(a).astype(np.float32) / 255.0)
    B = rgb2lab(_arr(b).astype(np.float32) / 255.0)
    return float(deltaE_ciede2000(A, B).mean())


def _crop_bg(img) -> Image.Image:
    A = _arr(img); h, w = A.shape[:2]
    x0, y0, x1, y1 = BG_BOX
    return Image.fromarray(A[int(y0*h):int(y1*h), int(x0*w):int(x1*w)])


def bg_ssim(a, b) -> float:
    """SSIM over the fixed background box only (pure unintended-degradation signal)."""
    return ssim(_crop_bg(a), _crop_bg(b))


# ---- optional LPIPS (perceptual) -----------------------------------------
_LPIPS = None
def lpips(a, b):
    """Perceptual distance; returns None if torch/lpips not installed."""
    global _LPIPS
    try:
        import torch, lpips as lp
        if _LPIPS is None:
            _LPIPS = lp.LPIPS(net="alex")
        def t(x):
            arr = _arr(x).astype(np.float32) / 127.5 - 1.0
            return torch.tensor(arr).permute(2, 0, 1)[None]
        with torch.no_grad():
            return float(_LPIPS(t(a), t(b)).item())
    except Exception:
        return None


def all_metrics(cur, reference) -> dict:
    """Every metric of `cur` vs the pristine `reference` (original)."""
    return {
        "ssim": ssim(reference, cur),
        "psnr": psnr(reference, cur),
        "color_delta": color_delta(reference, cur),
        "bg_ssim": bg_ssim(reference, cur),
        "lpips": lpips(reference, cur),
    }
