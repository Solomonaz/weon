"""
VLM-based identity tooling for the model-consistency task.

Two roles, both runnable on the FREE OpenRouter vision tier:

  describe_identity(model_img)      -> structured attribute string
        Used by Strategy A: we turn the reference photo into an explicit,
        identity-locking description that gets injected into the generation
        prompt (fights the model's tendency to "average" a face).

  judge_identity(ref_img, gen_img)  -> {"score": 1-5, "same": bool, "reason": ...}
        VLM-as-judge for holistic same-person similarity. Complements the
        local ArcFace metric; catches things embeddings miss (hair, vibe)
        and is our human-perception proxy in the eval.
"""
from __future__ import annotations
import json, re
from openrouter_client import chat_vision

# --------------------------------------------------------------------------
DESCRIBE_SYSTEM = (
    "You are a forensic fashion-photography assistant. You describe a person's "
    "PERMANENT identity features precisely and neutrally, so an image model can "
    "reproduce the SAME individual. Never beautify, average, or idealize. "
    "Report what is actually there, including asymmetries and imperfections."
)

DESCRIBE_PROMPT = """Describe ONLY this person's stable identity features for faithful re-rendering.
Return concise, comma-separated phrases under these exact headings:

FACE: face shape, jawline, cheekbones, nose, lips, eyes (shape/spacing/color), eyebrows, notable asymmetry
SKIN: precise skin tone (warm/cool + depth), undertone, any freckles/marks/moles
HAIR: length, texture, color, hairline, style
FACIAL_HAIR: (or "none")
BUILD: body proportions, height impression, shoulder/hip ratio
DISTINCTIVE: tattoos, jewelry, scars, anything unusual (or "none")

Be specific and factual. No flattery, no adjectives like "beautiful"."""


def describe_identity(model_img: str, max_side: int = 768) -> str:
    """Return a structured identity description of the person in model_img."""
    return chat_vision(
        DESCRIBE_PROMPT, images=[model_img],
        system=DESCRIBE_SYSTEM, temperature=0.1, max_tokens=400,
        max_side=max_side,
    ).strip()


# --------------------------------------------------------------------------
JUDGE_SYSTEM = (
    "You are a strict identity-verification judge. Two images are shown: "
    "IMAGE 1 is the reference person, IMAGE 2 is a generated photoshoot. "
    "Decide whether IMAGE 2 depicts the SAME individual. Judge face identity "
    "first (most important), then skin tone, hair, and build. Be skeptical: "
    "generic 'model-like' beautification that erases the person's specific "
    "features counts as a FAILURE even if the result is attractive."
)

JUDGE_PROMPT = """Compare the reference person (IMAGE 1) with the generated person (IMAGE 2).
Rate how confidently they are the SAME person on a 1-5 scale:
5 = unmistakably the same individual
4 = same person, minor drift
3 = ambiguous / could be a relative
2 = probably a different person
1 = clearly a different person

Also flag which attributes drifted (face, skin_tone, hair, build).
Respond ONLY as JSON:
{"score": <1-5>, "same": <true/false>, "drifted": ["..."], "reason": "<one sentence>"}"""


def judge_identity(ref_img: str, gen_img: str, max_side: int = 768) -> dict:
    """VLM-as-judge holistic same-person score. Returns a dict (robust to noise)."""
    raw = chat_vision(
        JUDGE_PROMPT, images=[ref_img, gen_img],
        system=JUDGE_SYSTEM, temperature=0.0, max_tokens=250,
        max_side=max_side,
    )
    return _parse_json(raw)


def _parse_json(raw: str) -> dict:
    """Best-effort extraction of the JSON object from a VLM reply."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            d.setdefault("score", None)
            return d
        except json.JSONDecodeError:
            pass
    return {"score": None, "same": None, "drifted": [], "reason": raw.strip()[:200]}


if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else "data/models/mc1_woman_dark.png"
    print("=== identity description ===")
    print(describe_identity(img))
