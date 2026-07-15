"""
Local, zero-API-cost identity metrics for the model-consistency task.

  face_similarity(ref, gen)  -> cosine similarity of ArcFace embeddings (0..1)
        Primary metric. Uses InsightFace (buffalo_l) which detects+aligns the
        face and returns a 512-d identity embedding. Robust to pose/lighting.

  skintone_delta_e(ref, gen) -> CIEDE2000 color distance between skin patches
        Catches skin-tone drift (e.g. deep tones getting lightened) that a face
        embedding can miss. Lower = closer.

Both operate on file paths or PIL images. face_similarity returns None when a
face can't be detected (e.g. person too small in frame) -- that "no-face" case
is itself a reportable failure mode.
"""
from __future__ import annotations
import warnings
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image

# InsightFace emits noisy scikit-image FutureWarnings on every face align; mute.
warnings.filterwarnings("ignore", category=FutureWarning)

# ---- ArcFace via InsightFace (lazy singleton) ----------------------------
_FACE_APP = None

def _get_face_app():
    global _FACE_APP
    if _FACE_APP is None:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l",
                           providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        _FACE_APP = app
    return _FACE_APP


def _load_bgr(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    img = img.convert("RGB")
    return np.array(img)[:, :, ::-1].copy()   # RGB -> BGR for insightface


def _largest_face(img):
    faces = _get_face_app().get(_load_bgr(img))
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))


def face_embedding(img) -> Optional[np.ndarray]:
    f = _largest_face(img)
    if f is None:
        return None
    e = f.normed_embedding
    return e / (np.linalg.norm(e) + 1e-9)


def face_similarity(ref, gen) -> Optional[float]:
    """Cosine similarity of ArcFace embeddings; None if a face is missing."""
    a, b = face_embedding(ref), face_embedding(gen)
    if a is None or b is None:
        return None
    return float(np.dot(a, b))   # already normalized -> cosine in [-1,1]


# ---- Skin-tone drift (CIEDE2000) -----------------------------------------
def _skin_patch_lab(img) -> Optional[np.ndarray]:
    """Mean CIELAB of skin pixels, using the detected face box + a skin mask."""
    f = _largest_face(img)
    rgb = np.array((Image.open(img) if isinstance(img, (str, Path)) else img).convert("RGB"))
    if f is not None:
        x1, y1, x2, y2 = [int(v) for v in f.bbox]
        x1, y1 = max(x1, 0), max(y1, 0)
        crop = rgb[y1:y2, x1:x2]
    else:
        crop = rgb  # fall back to whole image
    if crop.size == 0:
        return None
    # simple skin heuristic in YCrCb to drop background pixels
    from skimage.color import rgb2ycbcr, rgb2lab
    ycc = rgb2ycbcr(crop)
    cr, cb = ycc[:, :, 1], ycc[:, :, 2]
    mask = (cr > 135) & (cr < 180) & (cb > 85) & (cb < 135)
    if mask.sum() < 50:
        mask = np.ones(cr.shape, bool)
    lab = rgb2lab(crop.astype(np.float32) / 255.0)
    return lab[mask].mean(axis=0)


def skintone_delta_e(ref, gen) -> Optional[float]:
    """CIEDE2000 distance between mean skin colors. Lower = closer."""
    la, lb = _skin_patch_lab(ref), _skin_patch_lab(gen)
    if la is None or lb is None:
        return None
    from skimage.color import deltaE_ciede2000
    return float(deltaE_ciede2000(la.reshape(1, 1, 3), lb.reshape(1, 1, 3))[0, 0])


if __name__ == "__main__":
    import sys
    a, b = sys.argv[1], sys.argv[2]
    print("face cosine  :", face_similarity(a, b))
    print("skin deltaE  :", skintone_delta_e(a, b))
