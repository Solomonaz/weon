"""
Task 4 — the three edit-chain strategies.

  run_naive(...)          BASELINE: edit the previous output each step (compounds).
  run_diff_composite(...) STRATEGY 1 (spatial): after each edit, paste the previous
                          image's pixels back everywhere the edit didn't change, so
                          untouched regions stay pixel-identical.
  run_rebase(...)         STRATEGY 2 (temporal): always edit the PRISTINE ORIGINAL
                          with the accumulated instructions in one shot, so damage
                          never compounds across the chain.

Each returns the list of per-step output image paths (step 1..N); step 0 is the
original. All use the SAME plain edit prompt — only the pipeline differs.
"""
from __future__ import annotations
from pathlib import Path
from edit_ops import edit_image, load_work, change_mask, composite_preserve


def run_naive(start: str, instructions: list[str], outdir: str) -> list[str]:
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    cur = str(start)
    paths = []
    for i, instr in enumerate(instructions, 1):
        out = str(outdir / f"step{i}.png")
        edit_image(cur, instr, out)     # edit the (already-edited) previous image
        paths.append(out)
        cur = out                        # <-- compounding happens here
    return paths


def run_diff_composite(start: str, instructions: list[str], outdir: str) -> list[str]:
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    prev = load_work(start)
    paths = []
    for i, instr in enumerate(instructions, 1):
        raw_out = str(outdir / f"step{i}_raw.png")
        edit_image(_save_tmp(prev, outdir, i), instr, raw_out)
        after = load_work(raw_out)
        mask = change_mask(prev, after)             # what the edit actually changed
        merged = composite_preserve(prev, after, mask)  # restore untouched pixels
        out = str(outdir / f"step{i}.png")
        merged.save(out)
        paths.append(out)
        prev = merged                                # next edit builds on the clean composite
    return paths


def run_rebase(start: str, instructions: list[str], outdir: str) -> list[str]:
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(1, len(instructions) + 1):
        # re-apply instructions 1..i to the PRISTINE original in one shot
        combined = _combine(instructions[:i])
        out = str(outdir / f"step{i}.png")
        edit_image(start, combined, out)
        paths.append(out)
    return paths


# ---- helpers -------------------------------------------------------------
def _combine(instrs: list[str]) -> str:
    if len(instrs) == 1:
        return instrs[0]
    joined = "; ".join(f"({j+1}) {s}" for j, s in enumerate(instrs))
    return ("Apply ALL of the following edits together to the original image: "
            + joined)


def _save_tmp(img, outdir, i) -> str:
    p = str(Path(outdir) / f"step{i}_in.png")
    img.save(p)
    return p
