"""
Build the Task 3 Word report (report/Task3_Report.docx) with python-docx.

Images are placed INDIVIDUALLY next to the point they illustrate:
  - Section 2 shows the specific failing baselines (reference vs baseline).
  - Section 5 shows per-person before/after (reference | baseline | A | B),
    each image separately embedded with its own caption + scores.

Run yourself:  python make_report_docx.py
No API calls, no cost -- pure local document generation from existing artifacts.
"""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).parent
CHART = ROOT / "outputs/task3/similarity_chart.png"
OUT = ROOT / "report/Task3_Report.docx"

REF = {
    "mc1": "data/models/mc1_woman_dark.png",
    "mc2": "data/models/mc2_woman_light.png",
    "mc3": "data/models/mc3_man_beard.png",
}
def res(person, cond):   # path to a result image
    folder = {"mc1": "mc1_woman_dark", "mc2": "mc2_woman_light", "mc3": "mc3_man_beard"}[person]
    return f"outputs/task3/{folder}/{cond}.png"


def small(path, max_side=None):
    """No downscaling: embed the original full-resolution image as-is.
    python-docx stores the original bytes; the Inches(width) below only sets the
    DISPLAY size, so full quality is preserved (sharp when zoomed/printed)."""
    return str(path)


doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)


def h(t, lvl=1): doc.add_heading(t, level=lvl)
def p(t, bold=False, italic=False):
    par = doc.add_paragraph(); r = par.add_run(t); r.bold, r.italic = bold, italic; return par
def bullets(items):
    for it in items: doc.add_paragraph(it, style="List Bullet")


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


def _cell_img(cell, path, caption, width):
    para = cell.paragraphs[0]; para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(small(path), width=Inches(width))
    cap = cell.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cap.add_run(caption); cr.italic = True; cr.font.size = Pt(8)


def img_row(items):
    """items = [(path, caption), ...] -> one row of separate, captioned images."""
    n = len(items); width = {2: 2.9, 3: 2.0, 4: 1.5}.get(n, 6.0 / n)
    t = doc.add_table(rows=1, cols=n)
    for i, (path, cap) in enumerate(items):
        _cell_img(t.rows[0].cells[i], path, cap, width)


# ---------------- Title ----------------
doc.add_heading("Task 3 — Improving Human Model Consistency in AI Photoshoots", 0)
p("Goal: keep the generated person recognizably the same individual (face, skin tone, "
  "hair, build) when a black-box image model composes them into a scene wearing a "
  "garment. Constraint: no fine-tuning — only levers around the model.", italic=True)
p("Setup: image model google/gemini-3.1-flash-image (Nano Banana 2) via OpenRouter, "
  "treated as a black box. Identity described/judged with a VLM (gemini-2.5-flash). "
  "Metrics run locally (free): ArcFace (InsightFace buffalo_l) + skin-tone ΔE. "
  "Test set: 3 people spanning skin tone / gender / hair, in one forest scene + field jacket.")

# ---------------- 1. TL;DR ----------------
h("1. TL;DR", 1)
bullets([
    "The model preserves identity only moderately and unreliably: baseline ArcFace ranged "
    "0.45–0.78; one case (mc2) fell to 0.45 — effectively a different person.",
    "Root cause is stochasticity, not a fixed bias. The same prompt yields wildly "
    "different identities: one person's 3 samples scored [0.40, 0.78, 0.46].",
    "Best-of-N with automatic ArcFace selection (Strategy B) is the reliable lever — "
    "improved all 3 people (avg +0.08), never hurt.",
    "Identity-descriptive prompting (Strategy A) is a gamble — rescued the worst case "
    "(mc2 +0.20) but broke the best case (mc3 −0.22).",
    "Skin-tone drift is the hardest failure and is not fixed by face-based selection.",
    "The VLM-as-judge is unusable as a gate — it said '5/5, same person' for a case "
    "ArcFace correctly scored 0.45. Trust the face embedding.",
])

# ---------------- 2. Failure analysis (images inline) ----------------
h("2. Failure-mode analysis (taxonomy)", 1)
p("From the baseline (naïve-prompt) generations, scored on ArcFace, skin ΔE, face scale.")
table(["Failure mode", "Definition", "Baseline cases"], [
    ["Identity loss", "Reads as a different person (ArcFace < 0.50)", "1 (mc2)"],
    ["Skin-tone shift", "Noticeable tone drift (ΔE > 8), severe > 12", "2 (mc1, mc2 severe)"],
    ["Hair change", "Hair style/colour differs from the reference (visual check)", "1 (mc2)"],
    ["Small-face scale", "Face < 2% of frame → identity hard to hold", "3 (all)"],
    ["Metric disagreement", "VLM says 'same' but ArcFace < 0.6", "1 (mc2)"],
], widths=[1.6, 3.4, 1.4])

p("Failure 1 — Identity loss + hair change + severe skin shift (mc2).", bold=True)
p("The naïve generation produced a recognizably different woman (drifted face + changed "
  "hair style), and over-warmed her skin. ArcFace 0.45 (below the 0.50 'different person' "
  "line), skin ΔE 12.8 (severe).")
img_row([(REF["mc2"], "Input reference (mc2)"),
         (res("mc2", "baseline"), "Baseline — ArcFace 0.45, ΔE 12.8: different person")])

p("Failure 2 — Skin-tone drift on deep skin (mc1).", bold=True)
p("Face identity mostly held (0.74) but the deep skin tone shifted noticeably (ΔE 9.2) — "
  "the attribute the face embedding under-weights.")
img_row([(REF["mc1"], "Input reference (mc1)"),
         (res("mc1", "baseline"), "Baseline — ArcFace 0.74, ΔE 9.2: skin drifted")])

p("Failure 3 — Small-face scale (all shots).", bold=True)
p("These are full-body fashion shots, so the face occupies <2% of the frame in every "
  "image — the structural reason identity is fragile here (the model renders a tiny face "
  "and ArcFace must judge it). Visible in every generation above and below.")
p("(mc3's baseline preserved identity well at 0.78, so it is not a failure example here. "
  "The separate finding that Strategy A backfired on mc3 is reported under Results.)",
  italic=True)

# ---------------- 3. Strategies ----------------
h("3. Strategies tested", 1)
p("Two deliberately distinct directions (better input vs. automated selection):")
p("Strategy A — Identity-descriptive prompting.", bold=True)
p("A VLM extracts a factual, anti-beautification description (face, skin, hair, build), "
  "injected into the prompt with explicit negatives ('do not beautify, smooth, slim, "
  "youthen, or average the face'). 1 extra VLM call.")
p("Strategy B — Best-of-N + identity-gated retry.", bold=True)
p("Generate N=3 candidates, score each with ArcFace, keep the best; if none clear a 0.55 "
  "gate, regenerate. Cost ≈ N× baseline.")

# ---------------- 4. Evaluation ----------------
h("4. Evaluation methodology", 1)
bullets([
    "Primary — ArcFace cosine (InsightFace, local, free). Validated: same photo = 1.00, "
    "different people < 0.10. Convention: >0.5 same, >0.65 confident.",
    "Skin-tone ΔE (CIEDE2000) on the detected skin patch.",
    "VLM-as-judge (1–5) as a human-perception proxy.",
    "Human sanity check — eyeballing the before/after images.",
])
p("Honest caveat: the VLM judge saturated at 5 and even called the 0.45-ArcFace case "
  "'unmistakably the same person.' Too lenient to gate on; ArcFace was the only "
  "discriminating automatic signal. Single-sample differences under ~0.05 are run noise.")

# ---------------- 5. Results (per-person before/after, images inline) ----------------
h("5. Results", 1)
p("Per person: reference → baseline → Strategy A → Strategy B, each image separate with "
  "its ArcFace / skin-ΔE scores. Chart of all cases below.")

p("mc1 — deep-skinned woman.", bold=True)
p("Both strategies helped face slightly; best-of-N also fixed the skin drift (ΔE 9.2 → 5.4).")
img_row([(REF["mc1"], "reference"),
         (res("mc1", "baseline"), "baseline · 0.74 / ΔE 9.2"),
         (res("mc1", "strategy_a"), "Strategy A · 0.79 / ΔE 7.8"),
         (res("mc1", "strategy_b"), "Strategy B · 0.78 / ΔE 5.4")])

p("mc2 — light-skinned woman (the hard case).", bold=True)
p("Baseline lost identity (0.45). Both strategies rescued it, but best-of-N worsened skin "
  "(ΔE 13.5) — face-selection ≠ skin fidelity.")
img_row([(REF["mc2"], "reference"),
         (res("mc2", "baseline"), "baseline · 0.45 / ΔE 12.8"),
         (res("mc2", "strategy_a"), "Strategy A · 0.65 / ΔE 7.1"),
         (res("mc2", "strategy_b"), "Strategy B · 0.63 / ΔE 13.5")])

p("mc3 — bearded man (where prompting backfired).", bold=True)
p("Baseline was already strong (0.78). Strategy A HURT it (0.56); best-of-N improved it "
  "to the best result (0.81).")
img_row([(REF["mc3"], "reference"),
         (res("mc3", "baseline"), "baseline · 0.78 / ΔE 6.8"),
         (res("mc3", "strategy_a"), "Strategy A · 0.56 / ΔE 8.0"),
         (res("mc3", "strategy_b"), "Strategy B · 0.81 / ΔE 7.7")])

p("ArcFace identity similarity across all cases:", bold=True)
if CHART.exists():
    doc.add_picture(small(CHART, 900), width=Inches(5.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

table(["Person", "baseline", "Strategy A", "Strategy B"], [
    ["mc1 (deep-skin woman)", "0.74", "0.79", "0.78"],
    ["mc2 (light-skin woman)", "0.45", "0.65", "0.63"],
    ["mc3 (bearded man)", "0.78", "0.56", "0.81"],
    ["average", "0.66", "0.67", "0.74"],
], widths=[2.3, 1.4, 1.4, 1.4])

p("What the numbers say:", bold=True)
bullets([
    "Strategy B is the robust win — +0.04 / +0.18 / +0.03, positive for everyone, highest "
    "average (0.74). Candidate spreads (mc1 [0.40, 0.78, 0.46]) show it rescuing variance.",
    "Strategy A is high-variance — +0.20 for mc2 but −0.22 for mc3. Not safe as a blanket "
    "policy; promising as a targeted rescue for failing cases.",
    "Face-selection ≠ skin fidelity — best-of-N can worsen skin tone (mc2 12.8 → 13.5).",
])
p("Negative result (kept deliberately): identity-descriptive prompting does not reliably "
  "improve consistency and can significantly harm it.")

# ---------------- 6. Robustness & cost ----------------
h("6. Robustness & cost", 1)
p("Robustness across people is uneven: best-of-N held up across all skin tones/genders; "
  "prompting did not. Robustness must be measured per-attribute (face vs skin), not just "
  "on face — mc1 was fine on identity but among the worst on skin drift.")
p("Cost (measured): Nano Banana 2 ≈ $0.05–0.10 per image.")
bullets([
    "baseline: 1 call (~$0.07) · Strategy A: 1 call + 1 VLM (~$0.07) · Strategy B: 3 calls "
    "(~$0.21), more with retries.",
    "At scale, best-of-3 ≈ 3× cost and 3× latency — buys a large reliability gain "
    "(turns a 0.45 lottery into a selected ~0.7).",
    "The ArcFace gate is free/local, so quality-gating adds negligible cost.",
])

# ---------------- Limitations ----------------
h("Limitations (honest scope)", 1)
bullets([
    "Small, single-condition test set: only 3 people, 1 environment, 1 garment, and 1 shot "
    "type (full-body). The brief asks for graceful degradation across shot types (close-up vs "
    "full-body, frontal vs profile) — not covered here. Every shot is full-body, so the face is "
    "<2% of frame in all cases; results may not transfer to close-ups.",
    "Single sample per cell: given the model's high run-to-run variance, the baseline/A/B "
    "comparison is noisy (differences under ~0.05 are within that noise). n≥3 per cell would "
    "firm up the conclusions.",
    "Metric caveats: ArcFace is the only reliable automatic signal; the VLM judge saturated and "
    "is not trustworthy as a gate; skin-tone ΔE uses a coarse patch.",
    "Scope: no shot-type sweep, no face-crop conditioning, no two-stage refinement (see next).",
])

# ---------------- 7. Next ----------------
h("7. What I'd try next", 1)
bullets([
    "Face-crop conditioning — pass a tight face crop as an extra reference (small-face "
    "scale suggests the model isn't seeing enough face detail).",
    "Two-stage face refinement — generate the scene, then inpaint only the face.",
    "Targeted (not blanket) prompting — apply the description only when a first pass fails "
    "the ArcFace gate.",
    "A dedicated skin-tone gate in best-of-N (multi-objective: face AND ΔE).",
    "Replace the VLM judge with ArcFace-only gating or a stricter judge prompt.",
    "Repeat-sample the A/B comparison (n≥3 per cell) to separate real effects from noise.",
])
doc.add_paragraph()
p("Reproduce: pip install -r requirements.txt → set OPENROUTER_API_KEY in .env → "
  "python run_task3.py → python analyze_failures.py", italic=True)

doc.save(str(OUT))
print(f"wrote {OUT}")
