"""
Build the Task 4 Word report (report/Task4_Report.docx) with python-docx:
formatted headings, tables, and the embedded degradation curve + step grid
(full resolution, no downscaling).

Run yourself:  python make_report_docx.py   (no API calls, no cost)
"""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).parent
CURVE = ROOT / "outputs/exp1/degradation_curve.png"
ORIG = ROOT / "outputs/exp1/step0_original.png"
OUT = ROOT / "report/Task4_Report.docx"

EDITS = ["top → red", "make her smile", "sneakers → brown boots",
         "gold hoop earrings", "trousers → light-blue jeans"]
STRATS = [("naive", "naive"), ("diff_composite", "diff-composite"), ("rebase", "re-base")]

# honest observations (human sanity check on the actual step images)
OBS = [
    "Observation: clean — all three apply the red top with no unrequested change.",
    "Observation: clean — the smile is applied in all three with no unrequested change.",
    "Observation: only the footwear was requested, but naive and re-base also shortened the "
    "trouser length — an unrequested change to a region we did not edit. Diff-composite kept "
    "the trousers exactly as before (only the shoes change).",
    "Observation: clean — the earrings are applied with no unrequested drift in any strategy.",
    "Observation: all three apply the intended jeans. Re-base renders the trouser length "
    "differently again (longer) — an inconsistency from re-generating the whole image each "
    "time; naive and diff-composite stay consistent here.",
]

# per-step SSIM for captions
_R = json.loads((ROOT / "outputs/exp1/results.json").read_text())
def ssim_at(strat, step):
    try:
        return _R["strategies"][strat][step-1]["ssim"]
    except Exception:
        return None

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)


def h(t, lvl=1): doc.add_heading(t, level=lvl)
def p(t, bold=False, italic=False):
    par = doc.add_paragraph(); r = par.add_run(t); r.bold, r.italic = bold, italic; return par
def bullets(items):
    for it in items: doc.add_paragraph(it, style="List Bullet")
def pic(path, width):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

def _cell_img(cell, path, caption, width):
    para = cell.paragraphs[0]; para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if Path(path).exists():
        para.add_run().add_picture(str(path), width=Inches(width))  # full-res, no downscale
    cap = cell.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption); r.italic = True; r.font.size = Pt(8)

def img_row(items, width):
    """items = [(path, caption), ...] -> one row of separate, full-res images."""
    t = doc.add_table(rows=1, cols=len(items))
    for i, (path, cap) in enumerate(items):
        _cell_img(t.rows[0].cells[i], path, cap, width)


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Light Grid Accent 1"
    for i, hd in enumerate(headers):
        run = t.rows[0].cells[i].paragraphs[0].add_run(hd); run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row): cells[i].text = str(val)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows: row.cells[i].width = Inches(w)
    return t


# ---------------- Title ----------------
doc.add_heading("Task 4 — Image Editing Without Degradation", 0)
p("Goal: keep the regions a user didn't ask to change pristine across a chain of "
  "instruction-based edits, using only black-box levers (no fine-tuning). Each edit sends "
  "the whole image through the model, so untouched areas degrade and the damage compounds.",
  italic=True)
p("Setup: editor google/gemini-3.1-flash-image (Nano Banana 2) via OpenRouter, as a black "
  "box. Test image: WEON's provided exp1_iter0_base. One 5-edit chain, run three ways, "
  "scored per step against the pristine original (SSIM, PSNR, colour ΔE, background-SSIM). "
  "Edits: (1) top→red, (2) smile, (3) sneakers→brown boots, (4) gold hoop earrings, "
  "(5) white trousers→light-blue jeans.")

# ---------------- 1. TL;DR ----------------
h("1. TL;DR", 1)
bullets([
    "Naive sequential editing changes regions the user didn't touch: asking only to swap the "
    "shoes (edit 3) also shortened the trousers. Over 5 edits whole-image SSIM fell 1.00 → 0.84. "
    "(Backgrounds stayed visually unchanged in every strategy — the small background-SSIM "
    "differences are sub-perceptual pixel drift from re-rendering, not visible damage.)",
    "Diff-based compositing is the clear winner: it prevented the unrequested trouser change "
    "(kept the original trousers), giving the best final SSIM (0.882) and lowest colour drift, "
    "and it keeps every unedited pixel identical (background SSIM ~0.995) — at zero extra API "
    "cost (compositing is local).",
    "Re-basing breaks the compounding but still re-renders the whole frame, so it also altered "
    "the trousers (shorter at edit 3, longer at edit 5).",
    "Methodology point: whole-image SSIM conflates intended edits with degradation (edit 5 "
    "swaps trousers), so the background box is the truer degradation signal — and there "
    "diff-composite is essentially flat.",
])

# ---------------- 2. Failure analysis ----------------
h("2. Failure-mode analysis (naive baseline)", 1)
p("The naive chain triggered all five degradation modes (see degradation_taxonomy.md):")
table(["Failure mode", "Evidence in the naive run"], [
    ["Unrequested-region change (eye-visible)", "only shoes requested (edit 3) yet the trousers shortened — naive and re-base; diff-composite prevents it"],
    ["Compounding decline", "SSIM falls every step, monotonically (1.00→…→0.84)"],
    ["Poison edit", "edit 5 causes an outsized drop (0.92 → 0.84) the chain can't recover from"],
    ["Sub-perceptual pixel drift", "the never-edited background strip drifts at the pixel level (SSIM 0.986 → 0.953) from re-rendering — measurable but NOT visible; diff-composite removes it"],
    ["Colour drift", "accumulated ΔE reaches 5.3"],
    ["Sharpness loss", "PSNR falls 26.3 → 17.7 dB"],
], widths=[2.0, 4.2])
p("How it accumulates: monotonic — each edit adds damage, no self-correction. The "
  "degradation is both near the edits and everywhere (the background proves 'everywhere').")
pic(CURVE, 6.3)
p("Left: whole-image SSIM (drops partly from intended edits). Right: background-strip SSIM — a "
  "sub-perceptual pixel-fidelity check; backgrounds look unchanged to the eye, but naive/re-base "
  "drift slightly while diff-composite stays pixel-identical.", italic=True)

# ---------------- 3. Strategies ----------------
h("3. Strategies tested", 1)
p("Two distinct directions (both named in the brief); all three use the same plain edit "
  "prompt so we isolate the pipeline effect.")
bullets([
    "Naive (baseline): edit the previous output each step — damage compounds.",
    "Strategy 1 — Diff-based compositing (spatial): after each edit, paste the previous "
    "image's pixels back everywhere the edit didn't change → untouched regions stay "
    "pixel-identical.",
    "Strategy 2 — Re-base (temporal): always edit the pristine original with the accumulated "
    "instructions in one shot → damage never compounds.",
])

# ---------------- 4. Evaluation ----------------
h("4. Evaluation methodology", 1)
bullets([
    "SSIM / PSNR / colour-ΔE of each step vs the pristine original.",
    "Background-box SSIM (a top strip no edit targets) — a pixel-fidelity check; here the "
    "differences are sub-perceptual (backgrounds look unchanged), flagging that naive/re-base "
    "silently re-render pixels while diff-composite prevents it.",
    "LPIPS supported (optional; needs torch — not run here).",
])
p("Honest caveat: whole-image SSIM drops both from real degradation and from the intended "
  "edits themselves (a trouser swap legitimately lowers similarity). So we treat "
  "background-box SSIM as the primary degradation metric and read whole-image SSIM as an "
  "upper bound on damage.")

# ---------------- 5. Results ----------------
h("5. Results", 1)
p("Same 5-edit chain, three strategies, side by side at each step (individual full-res "
  "frames). Original for reference:")
img_row([(ORIG, "step 0 — original")], 2.3)
for i in range(1, 6):
    p(f"Edit {i}: {EDITS[i-1]}", bold=True)
    row = []
    for key, label in STRATS:
        s = ssim_at(key, i)
        cap = f"{label}" + (f" · SSIM {s:.2f}" if s is not None else "")
        row.append((ROOT / f"outputs/exp1/{key}/step{i}.png", cap))
    img_row(row, 1.8)
    p(OBS[i-1], italic=True)

p("Per-strategy summary (vs pristine original, final step):", bold=True)
table(["Strategy", "final SSIM ↑", "total drop ↓", "background drop ↓", "colour ΔE ↓"], [
    ["naive", "0.841", "0.159", "0.047", "5.30"],
    ["diff-composite", "0.882", "0.118", "0.005  ✅", "4.27"],
    ["re-base", "0.860", "0.140", "0.023", "5.25"],
], widths=[1.7, 1.3, 1.2, 1.6, 1.2])
p("What the numbers say:", bold=True)
bullets([
    "Diff-composite wins on every metric and, most tellingly, preserves unrequested regions: "
    "when only the shoes were requested (edit 3) it kept the trousers unchanged, while naive "
    "and re-base shortened them. Its near-zero background drop (0.005) confirms it keeps unedited "
    "pixels identical (the backgrounds look unchanged either way). All intended edits still land.",
    "Re-base beats naive on the metrics (background 0.977 vs 0.953) by breaking the compounding, "
    "but it still re-renders the whole frame, so it visibly altered the trousers (shorter at "
    "edit 3, longer at edit 5) — it can't match diff-composite's pixel-exact preservation.",
    "The universal SSIM dip at edit 5 is the intended jeans swap, not degradation — the "
    "background metric stays flat for diff-composite while whole-image SSIM falls.",
])
p("Negative/limit result (kept): diff-composite's whole-image SSIM still drops at edit 5, "
  "because its change-mask correctly allows the large trouser edit through — preservation "
  "and legitimate change are in tension.")

# ---------------- 6. Robustness & cost ----------------
h("6. Robustness & cost", 1)
p("Cost: diff-composite uses the same number of API calls as naive (1 edit/step); the "
  "compositing is local CPU (free). So it buys near-perfect preservation at ~zero extra API "
  "cost — the strongest practical result. Re-base is also 1 call/step (prompts grow).")
p("Robustness / the tension the brief flags:", bold=True)
bullets([
    "Diff-composite relies on the change-mask. It shines for local edits (as here). For "
    "global edits — background swap, relighting — 'unedited region' is ill-defined; pasting "
    "original pixels back would block the edit or create seams (we feather mask edges). Such "
    "edits should bypass compositing.",
    "Re-base degrades as the chain grows: cramming many instructions into one shot risks the "
    "model dropping or muddling some edits (instruction overload).",
])

# ---------------- Limitations ----------------
h("Limitations (honest scope)", 1)
bullets([
    "One image, one short chain: a single starting image (exp1) and 5 edits, at the low end of "
    "the brief's 5–10. A second example (exp4 is ready) and a longer 8–10-edit chain would "
    "strengthen the degradation curve.",
    "Local edits only: all five edits are local. We did NOT test a global edit (background swap, "
    "relighting) — exactly the case where diff-composite's 'unedited region' assumption breaks "
    "and it could seam or block the edit. The tension is discussed (§6) but not demonstrated.",
    "Background signal is sub-perceptual at 5 edits: the bg-SSIM differences are not visible on "
    "this chain; they matter only as a leading indicator over much longer chains. The clearly "
    "visible finding is the trouser drift.",
    "Change-mask fragility: diff-composite relies on a pixel-diff mask; a model that globally "
    "re-registers/shifts the image between edits would defeat it (semantic masks would help).",
    "LPIPS not run (torch not installed); SSIM/PSNR/ΔE only.",
])

# ---------------- 7. Next ----------------
h("7. What I'd try next", 1)
bullets([
    "Edit-type router: apply diff-composite only to local edits; let global edits "
    "(relighting/background) re-render freely.",
    "Combine both: re-base to avoid compounding AND composite to preserve.",
    "Semantic (segmentation) masks instead of pixel-diff, to survive model re-registration.",
    "Measure only outside the intended region (via the mask) to remove the intended-edit "
    "confound.",
    "LPIPS + a per-edit background-SSIM gate that rejects/retries a bad edit.",
])
doc.add_paragraph()
p("Reproduce: cd task4 → python run_task4.py → python analyze_degradation.py", italic=True)

doc.save(str(OUT))
print(f"wrote {OUT}")
