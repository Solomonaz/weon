"""
Task 4 driver — run a 5-edit chain three ways (naive / diff-composite / re-base),
score every step against the pristine original, and emit:
  outputs/<case>/degradation_curve.png   SSIM & bg-SSIM vs edit count (3 strategies)
  outputs/<case>/step_grid.png           same chain, strategies side by side per step
  outputs/<case>/results.json            per-step metrics

Run it yourself:   python run_task4.py
Generates via OpenRouter (Nano Banana 2); needs OPENROUTER_API_KEY in ../.env.
Cost note: each case = naive(5) + diff(5) + rebase(5) ≈ 15 edits (~$1 at ~$0.07/edit).
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, "src")

from edit_ops import load_work
import degrade_metrics as M
from chains import run_naive, run_diff_composite, run_rebase
from PIL import Image, ImageDraw

# --- test cases: WEON's provided starting images -------------------------
CASES = {
    "exp1": "data/exp1_iter0_base.jpg",
    # "exp4": "data/exp4_iter0_base.jpg",   # uncomment for a 2nd example (more cost)
}

# --- a realistic 5-edit chain (mostly local edits) -----------------------
INSTRUCTIONS = [
    "change the black crop top to a red crop top",
    "make her smile",
    "change the white sneakers to brown ankle boots",
    "add small gold hoop earrings",
    "change the white trousers to light blue jeans",
]

STRATEGIES = {
    "naive": run_naive,
    "diff_composite": run_diff_composite,
    "rebase": run_rebase,
}
OUTROOT = Path("outputs")


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def run_case(name, start):
    print(f"\n=== case {name} | {len(INSTRUCTIONS)} edits × {len(STRATEGIES)} strategies ===")
    original = load_work(start)
    case_dir = OUTROOT / name
    (case_dir).mkdir(parents=True, exist_ok=True)
    original.save(case_dir / "step0_original.png")

    results = {"instructions": INSTRUCTIONS, "strategies": {}}
    step_paths = {}
    for sname, fn in STRATEGIES.items():
        print(f"  [{sname}]")
        paths = fn(start, INSTRUCTIONS, str(case_dir / sname))
        step_paths[sname] = paths
        rows = []
        for i, p in enumerate(paths, 1):
            m = M.all_metrics(p, original)      # vs pristine original
            rows.append({"step": i, **m})
            print(f"     step{i}: ssim={fmt(m['ssim'])} bg_ssim={fmt(m['bg_ssim'])} "
                  f"psnr={fmt(m['psnr'],1)} dE={fmt(m['color_delta'],2)}")
        results["strategies"][sname] = rows

    (case_dir / "results.json").write_text(json.dumps(results, indent=2))
    build_curve(name, results)
    build_step_grid(name, start, step_paths)
    print(f"  artifacts -> {case_dir}/")


def build_curve(name, results):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing; skipping curve)"); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for sname, rows in results["strategies"].items():
        xs = [r["step"] for r in rows]
        ax[0].plot(xs, [r["ssim"] for r in rows], marker="o", label=sname)
        ax[1].plot(xs, [r["bg_ssim"] for r in rows], marker="o", label=sname)
    ax[0].set_title("Whole-image SSIM vs original"); ax[0].set_xlabel("edit #")
    ax[1].set_title("Background-strip SSIM (sub-perceptual pixel fidelity)"); ax[1].set_xlabel("edit #")
    for a in ax:
        a.set_ylabel("SSIM (higher = better)"); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(f"Degradation over edit count — case {name}")
    fig.tight_layout()
    out = OUTROOT / name / "degradation_curve.png"
    fig.savefig(out, dpi=120); print(f"  curve -> {out}")


def build_step_grid(name, start, step_paths):
    """Rows = steps (0..N), cols = original + each strategy. Side-by-side per step."""
    strategies = list(step_paths.keys())
    n_steps = len(INSTRUCTIONS)
    cell = 200
    cols = 1 + len(strategies)         # original col + strategies
    rows = n_steps + 1                 # header row of labels handled inline
    grid = Image.new("RGB", (cell*cols, cell*rows + 24), (255, 255, 255))
    d = ImageDraw.Draw(grid)
    d.text((8, 6), "step", fill=(0, 0, 0))
    for ci, s in enumerate(strategies, 1):
        d.text((ci*cell+8, 6), s, fill=(0, 0, 0))
    orig = Image.open(OUTROOT / name / "step0_original.png")
    for r in range(rows):
        y = r*cell + 24
        if r == 0:
            thumb = orig.copy(); thumb.thumbnail((cell-8, cell-8))
            grid.paste(thumb, (5, y+5)); d.text((8, y+5), "0 (orig)", fill=(200,0,0))
            continue
        d.text((8, y+cell//2), f"edit {r}", fill=(0, 0, 0))
        for ci, s in enumerate(strategies, 1):
            p = step_paths[s][r-1]
            im = Image.open(p); im.thumbnail((cell-8, cell-8))
            grid.paste(im, (ci*cell+5, y+5))
    out = OUTROOT / name / "step_grid.png"
    grid.save(out); print(f"  grid  -> {out}")


if __name__ == "__main__":
    for name, start in CASES.items():
        run_case(name, start)
