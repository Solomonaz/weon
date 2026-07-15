"""
Task 3 driver: run baseline vs Strategy A vs Strategy B across the test people,
score every result on the local metric harness, and emit a comparison grid +
a summary chart + a JSON results table.

Run:   python run_task3.py
Generates via OpenRouter (Nano Banana 2 by default); needs OPENROUTER_API_KEY in .env.
Select another model with the IMAGE_MODEL env var.
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, "src")

import backends
from pipeline import baseline, strategy_a, strategy_b, GenResult
from identity import judge_identity
from PIL import Image, ImageDraw

MODELS = {
    "mc1_woman_dark":  "data/models/mc1_woman_dark.png",
    "mc2_woman_light": "data/models/mc2_woman_light.png",
    "mc3_man_beard":   "data/models/mc3_man_beard.png",
}
ENV = "data/environments/forest.png"
GARMENT = "data/garments/g3_upload.jpg"
OUTROOT = Path("outputs/task3")


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def run_all():
    print(f"\n=== Task 3 run | backend={backends.BACKEND} ===\n")
    rows: list[GenResult] = []
    for name, ref in MODELS.items():
        outdir = OUTROOT / name
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"[{name}]")
        for fn in (baseline, strategy_a, strategy_b):
            try:
                r = fn(ref, ENV, GARMENT, str(outdir))
            except Exception as e:
                print(f"   {fn.__name__:11s} FAILED: {str(e)[:160]}")
                continue
            # VLM-as-judge: holistic same-person score (1-5) as a human proxy
            try:
                j = judge_identity(ref, r.out_path)
                r.vlm_score = j.get("score")
                r.vlm_reason = j.get("reason", "")
            except Exception as e:
                r.vlm_score, r.vlm_reason = None, f"judge error: {e}"
            rows.append(r)
            print(f"   {r.strategy:11s} face_sim={fmt(r.face_sim)} "
                  f"skin_dE={fmt(r.skin_de,1)} vlm={r.vlm_score} calls={r.n_calls}"
                  + (f" candidates={[fmt(c,2) for c in r.candidates]}" if r.candidates else ""))
        print()
    # persist table
    OUTROOT.mkdir(parents=True, exist_ok=True)
    table = [{k: v for k, v in r.__dict__.items() if k != "prompt"} for r in rows]
    (OUTROOT / "results.json").write_text(json.dumps(table, indent=2))
    build_grid(rows)
    build_chart(rows)
    print(f"Artifacts written under {OUTROOT}/")
    return rows


def build_grid(rows):
    """Reference | baseline | strategy_a | strategy_b, one row per person."""
    people = list(MODELS.keys())
    cols = ["reference", "baseline", "strategy_a", "strategy_b"]
    cell = 300
    grid = Image.new("RGB", (cell*len(cols), cell*len(people)+30), (255, 255, 255))
    d = ImageDraw.Draw(grid)
    by = {(r.person, r.strategy): r for r in rows}
    for ci, c in enumerate(cols):
        d.text((ci*cell+8, 6), c, fill=(0, 0, 0))
    for ri, name in enumerate(people):
        ref = MODELS[name]
        y = ri*cell+30
        # reference thumbnail
        im = Image.open(ref).convert("RGB"); im.thumbnail((cell-10, cell-10))
        grid.paste(im, (5, y+5))
        for ci, c in enumerate(cols[1:], start=1):
            r = by.get((ref, c))
            if r is None:
                d.text((ci*cell+8, y+cell//2), "(gen failed)", fill=(150, 150, 150))
                continue
            im = Image.open(r.out_path).convert("RGB")
            im.thumbnail((cell-10, cell-10))
            grid.paste(im, (ci*cell+5, y+5))
            d.text((ci*cell+8, y+cell-18),
                   f"sim={fmt(r.face_sim,2)} dE={fmt(r.skin_de,1)} vlm={r.vlm_score}",
                   fill=(200, 0, 0))
    out = OUTROOT / "comparison_grid.png"
    grid.save(out)
    print(f"grid  -> {out}")


def build_chart(rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed; skipping chart)")
        return
    people = list(MODELS.keys())
    strategies = ["baseline", "strategy_a", "strategy_b"]
    by = {(r.person, r.strategy): r for r in rows}
    import numpy as np
    x = np.arange(len(people)); w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, s in enumerate(strategies):
        vals = [((by[(MODELS[p], s)].face_sim or 0) if (MODELS[p], s) in by else 0)
                for p in people]
        ax.bar(x + (i-1)*w, vals, w, label=s)
    ax.axhline(0.55, ls="--", c="gray", lw=1, label="pass threshold")
    ax.set_xticks(x); ax.set_xticklabels(people, rotation=10)
    ax.set_ylabel("ArcFace identity similarity  (higher = better)")
    ax.set_title(f"Model consistency by strategy  (backend={backends.BACKEND})")
    ax.legend(); fig.tight_layout()
    out = OUTROOT / "similarity_chart.png"
    fig.savefig(out, dpi=120)
    print(f"chart -> {out}")


if __name__ == "__main__":
    run_all()
