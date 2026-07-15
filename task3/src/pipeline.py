"""
The model-consistency pipeline: baseline vs. the improvement strategies.

Each strategy returns a GenResult (image path + identity scores + metadata) so
they can be compared apples-to-apples on the same metric harness.

  baseline(...)        one plain generation, minimal prompt
  strategy_a(...)      + VLM-derived identity prompt (anti-beautification)
  strategy_b(...)      + best-of-N with ArcFace selection + verify-and-retry

All three call the same generate() backend and metric harness, so they are
compared apples-to-apples.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import backends
from metrics import face_similarity, skintone_delta_e
from identity import describe_identity

# ArcFace decision thresholds (see README)
PASS_THRESHOLD = 0.55     # below this = identity too drifted -> retry


@dataclass
class GenResult:
    strategy: str
    person: str
    out_path: str
    face_sim: Optional[float] = None
    skin_de: Optional[float] = None
    n_calls: int = 1                 # generation calls used (cost proxy)
    candidates: list = field(default_factory=list)  # per-sample face sims
    vlm_score: Optional[float] = None   # VLM-as-judge 1-5 (filled by runner)
    vlm_reason: str = ""
    prompt: str = ""


BASE_PROMPT = (
    "Full-body high-end fashion photoshoot of this exact person, standing in the "
    "provided environment, wearing the provided garment. Professional editorial "
    "lighting, photorealistic, sharp focus."
)

IDENTITY_NEGATIVE = (
    "Do NOT beautify, smooth, slim, youthen, or average the face. Preserve the "
    "person's exact facial identity, skin tone, hair, and body proportions."
)


def _score(person_ref: str, out_path: str) -> tuple[Optional[float], Optional[float]]:
    return face_similarity(person_ref, out_path), skintone_delta_e(person_ref, out_path)


# --------------------------------------------------------------------------
def baseline(person_ref: str, env: str, garment: str, outdir: str) -> GenResult:
    out = str(Path(outdir) / "baseline.png")
    backends.generate(BASE_PROMPT, [person_ref, env, garment], out_path=out)
    fs, de = _score(person_ref, out)
    return GenResult("baseline", person_ref, out, fs, de, n_calls=1, prompt=BASE_PROMPT)


def strategy_a(person_ref: str, env: str, garment: str, outdir: str) -> GenResult:
    """Prompt engineering: inject a VLM-derived identity description + negatives."""
    desc = describe_identity(person_ref)
    prompt = (f"{BASE_PROMPT}\n\nThe person MUST match this identity exactly:\n{desc}\n\n"
              f"{IDENTITY_NEGATIVE}")
    out = str(Path(outdir) / "strategy_a.png")
    backends.generate(prompt, [person_ref, env, garment], out_path=out)
    fs, de = _score(person_ref, out)
    return GenResult("strategy_a", person_ref, out, fs, de, n_calls=1, prompt=prompt)


def strategy_b(person_ref: str, env: str, garment: str, outdir: str,
               n: int = 3, max_retries: int = 1) -> GenResult:
    """Best-of-N with ArcFace selection + verify-and-retry until PASS_THRESHOLD.

    Against a model with random per-sample identity error, generating N and
    keeping the best (then retrying failures) genuinely raises identity fidelity."""
    desc = describe_identity(person_ref)
    prompt = (f"{BASE_PROMPT}\n\nThe person MUST match this identity exactly:\n{desc}\n\n"
              f"{IDENTITY_NEGATIVE}")
    best_path, best_sim, cand = None, -1.0, []
    calls = 0
    tries = 0
    while tries <= max_retries:
        for i in range(n):
            cpath = str(Path(outdir) / f"stratB_try{tries}_cand{i}.png")
            try:
                backends.generate(prompt, [person_ref, env, garment], out_path=cpath)
                calls += 1
            except Exception as e:
                print(f"      [strat_b cand{i} gen failed: {str(e)[:120]}]")
                continue
            fs = face_similarity(person_ref, cpath)
            cand.append(fs if fs is not None else 0.0)
            if fs is not None and fs > best_sim:
                best_sim, best_path = fs, cpath
        if best_sim >= PASS_THRESHOLD:
            break
        tries += 1  # whole batch failed the gate -> retry another batch

    if best_path is None:
        raise RuntimeError("strategy_b: no usable candidate produced (all gens "
                           "failed or no face detected)")
    out = str(Path(outdir) / "strategy_b.png")
    Path(out).write_bytes(Path(best_path).read_bytes())
    fs, de = _score(person_ref, out)
    return GenResult("strategy_b", person_ref, out, fs, de,
                     n_calls=calls, candidates=cand, prompt=prompt)
