# Task 3 — Improving Human Model Consistency in AI Photoshoots

**Goal:** keep the generated person recognizably the *same individual* (face, skin
tone, hair, build) when a black-box image model composes them into a scene wearing
a garment. Constraint: **no fine-tuning** — only levers *around* the model.

**Setup:** image model `google/gemini-3.1-flash-image` (Nano Banana 2) via OpenRouter,
treated as a black box. Identity described/judged with a VLM (`gemini-2.5-flash`).
Metrics run locally (free): ArcFace (InsightFace `buffalo_l`) + skin-tone ΔE.
Test set: 3 people spanning skin tone / gender / hair — deep-skinned woman (mc1),
light-skinned woman (mc2), bearded man (mc3) — in one forest scene + field jacket.

---

## 1. TL;DR

- The model **preserves identity only moderately and unreliably**: baseline ArcFace
  ranged **0.45–0.78** across three people; one case (mc2) fell to 0.45 — effectively
  a *different person*.
- **Root cause is stochasticity, not a fixed bias.** The *same* prompt yields wildly
  different identities: one person's 3 samples scored **[0.40, 0.78, 0.46]**.
- **Best-of-N with automatic ArcFace selection (Strategy B) is the reliable lever** —
  improved all 3 people (avg **+0.08**), never hurt.
- **Identity-descriptive prompting (Strategy A) is a gamble** — rescued the worst case
  (mc2 +0.20) but broke the best case (mc3 −0.22). Net-flat, high-variance.
- **Skin-tone drift is the hardest failure**, worst on the extreme tones, and is *not*
  fixed by face-based selection (can even worsen it).
- **The VLM-as-judge is unusable as a gate** — it said "5/5, same person" for a case
  ArcFace (correctly) scored 0.45. Trust the face embedding.

---

## 2. Failure-mode analysis (taxonomy)

From the baseline (naïve-prompt) generations, scored on ArcFace, skin ΔE, and face
scale. See `outputs/task3/failure_taxonomy.md`.

| Failure mode | Definition | Baseline cases |
|---|---|---|
| **Identity loss** | Reads as a different person (ArcFace < 0.50) | 1 (mc2) |
| **Skin-tone shift** | Noticeable tone drift (ΔE > 8), severe > 12 | 2 (mc1, mc2 severe) |
| **Hair change** | Hair style/colour differs from the reference (visual check) | 1 (mc2) |
| **Small-face scale** | Face < 2% of frame → identity hard to hold | 3 (all) |
| **Metric disagreement** | VLM says "same" but ArcFace < 0.6 | 1 (mc2) |
| Identity drift (0.50–0.65) / no-face | — | 0 baseline |

**Reading it:**
- **Small-face scale is structural.** These are full-body fashion shots, so the face is
  <2% of the frame in *every* image. That's the underlying reason identity is fragile
  here — the model renders a tiny face and ArcFace must judge it.
- **Skin tone is the most damaged attribute**, and worst at the extremes (mc2 severe
  ΔE 12.8; mc1 ΔE 9.2).
- **The failure is inconsistent across people** — mc3 was fine at baseline (0.78),
  mc2 failed hard (0.45). There is no single "the model always does X" bias.

**Failure 1 — Identity loss + hair change + severe skin shift (mc2).** The naïve
generation produced a recognizably different woman (drifted face + changed hair style)
and over-warmed her skin (ArcFace 0.45, ΔE 12.8).

| Input reference (mc2) | Baseline — 0.45 / ΔE 12.8: different person |
|---|---|
| ![mc2 reference](../data/models/mc2_woman_light.png) | ![mc2 baseline](../outputs/task3/mc2_woman_light/baseline.png) |

**Failure 2 — Skin-tone drift on deep skin (mc1).** Face identity mostly held (0.74) but
the deep skin tone shifted noticeably (ΔE 9.2).

| Input reference (mc1) | Baseline — 0.74 / ΔE 9.2: skin drifted |
|---|---|
| ![mc1 reference](../data/models/mc1_woman_dark.png) | ![mc1 baseline](../outputs/task3/mc1_woman_dark/baseline.png) |

**Failure 3 — Small-face scale (all shots).** Full-body fashion shots put the face at
<2% of the frame in every image — the structural reason identity is fragile here.

*(mc3's baseline preserved identity well at 0.78, so it is not a failure example. The
separate finding that Strategy A backfired on mc3 is reported under Results.)*

---

## 3. Strategies tested

Two deliberately *distinct* directions (better input vs. automated selection):

**Strategy A — Identity-descriptive prompting.** A VLM extracts a factual,
anti-beautification description of the person (face, skin, hair, build) which is
injected into the generation prompt, plus explicit negatives ("do not beautify,
smooth, slim, youthen, or average the face"). *Hypothesis:* naming the specific
features stops the model averaging toward a generic face. 1 extra (free-ish) VLM call.

**Strategy B — Best-of-N + identity-gated retry.** Generate N=3 candidates, score each
with ArcFace, keep the best; if none clear a 0.55 gate, regenerate. *Hypothesis:* the
model's per-sample identity error is random, so sampling and selecting captures the
good tail. Cost ≈ N× baseline.

---

## 4. Evaluation methodology

- **Primary metric — ArcFace cosine** (InsightFace, local, free). Validated: same photo
  = 1.00, different people < 0.10. Convention: >0.5 same, >0.65 confident.
- **Skin-tone ΔE (CIEDE2000)** on the detected face/skin patch — catches tone drift the
  face embedding misses.
- **VLM-as-judge (1–5)** — intended as a human-perception proxy.
- **Human sanity check** — eyeballing the before/after grid.

**Honest caveat on the metrics themselves:** the **VLM judge saturated at 5** and even
called a 0.45-ArcFace case "unmistakably the same person." It is too lenient to gate on;
ArcFace was the only discriminating automatic signal. Also, single-sample comparisons
are **noisy** given the model's stochasticity — differences under ~0.05 are within run
noise.

---

## 5. Results

Per person: reference → baseline → Strategy A → Strategy B, each with ArcFace / skin-ΔE.

**mc1 — deep-skinned woman.** Both strategies helped face slightly; best-of-N also fixed
the skin drift (ΔE 9.2 → 5.4).

| reference | baseline · 0.74 / ΔE 9.2 | Strategy A · 0.79 / ΔE 7.8 | Strategy B · 0.78 / ΔE 5.4 |
|---|---|---|---|
| ![](../data/models/mc1_woman_dark.png) | ![](../outputs/task3/mc1_woman_dark/baseline.png) | ![](../outputs/task3/mc1_woman_dark/strategy_a.png) | ![](../outputs/task3/mc1_woman_dark/strategy_b.png) |

**mc2 — light-skinned woman (the hard case).** Baseline lost identity (0.45). Both
strategies rescued it, but best-of-N worsened skin (ΔE 13.5) — face-selection ≠ skin.

| reference | baseline · 0.45 / ΔE 12.8 | Strategy A · 0.65 / ΔE 7.1 | Strategy B · 0.63 / ΔE 13.5 |
|---|---|---|---|
| ![](../data/models/mc2_woman_light.png) | ![](../outputs/task3/mc2_woman_light/baseline.png) | ![](../outputs/task3/mc2_woman_light/strategy_a.png) | ![](../outputs/task3/mc2_woman_light/strategy_b.png) |

**mc3 — bearded man (where prompting backfired).** Baseline already strong (0.78).
Strategy A hurt it (0.56); best-of-N gave the best result (0.81).

| reference | baseline · 0.78 / ΔE 6.8 | Strategy A · 0.56 / ΔE 8.0 | Strategy B · 0.81 / ΔE 7.7 |
|---|---|---|---|
| ![](../data/models/mc3_man_beard.png) | ![](../outputs/task3/mc3_man_beard/baseline.png) | ![](../outputs/task3/mc3_man_beard/strategy_a.png) | ![](../outputs/task3/mc3_man_beard/strategy_b.png) |

**ArcFace identity similarity across all cases:**

![ArcFace identity similarity by strategy](../outputs/task3/similarity_chart.png)

ArcFace identity similarity (higher = better):

| Person | baseline | Strategy A | Strategy B |
|---|---|---|---|
| mc1 (deep-skin woman) | 0.74 | **0.79** | 0.78 |
| mc2 (light-skin woman) | **0.45** | 0.65 | 0.63 |
| mc3 (bearded man) | 0.78 | **0.56** | **0.81** |
| **average** | 0.66 | 0.67 | **0.74** |

Skin-tone ΔE (lower = better):

| Person | baseline | Strategy A | Strategy B |
|---|---|---|---|
| mc1 | 9.2 | 7.8 | **5.4** |
| mc2 | 12.8 | **7.1** | 13.5 |
| mc3 | 6.8 | 8.0 | 7.7 |

**What the numbers say:**
1. **Strategy B is the robust win** — +0.04 / +0.18 / +0.03, positive for *everyone*,
   highest average (0.74). The candidate spreads (e.g. mc1 **[0.40, 0.78, 0.46]**,
   mc3 [0.75, 0.81, 0.74]) show it is genuinely rescuing high-variance output.
2. **Strategy A is high-variance** — +0.20 for mc2 (rescued an identity-loss case) but
   −0.22 for mc3 (broke a case the model already did well). Likely the long description
   over-constrains an already-good face toward the description's generic reading. As a
   blanket policy it is **not safe**; as a *targeted rescue for failing cases* it is
   promising.
3. **Face-selection ≠ skin fidelity.** Best-of-N optimizes the face and can worsen skin
   tone (mc2 ΔE 12.8 → 13.5). A single metric is not enough; skin needs its own gate.

**Negative result (kept deliberately):** identity-descriptive prompting does not reliably
improve consistency and can significantly harm it. Useful to know before shipping it.

---

## 6. Robustness & cost

**Robustness across people:** the improvement is uneven. Best-of-N held up across all
skin tones/genders; prompting did not. The deep-skin case (mc1) was *not* the worst for
identity (mc2 was), but *was* among the worst for skin-tone drift — so robustness must be
measured per-attribute, not just on face.

**Cost (measured):** Nano Banana 2 ≈ **$0.05–0.10 per image** on OpenRouter.
- baseline: 1 call (~$0.07) · Strategy A: 1 call + 1 VLM (~$0.07) · Strategy B: 3 calls
  (~$0.21), more with retries.
- **At scale, best-of-3 ≈ 3× the generation cost and 3× latency.** Trade-off: it buys a
  large reliability gain (turns a 0.45 lottery into a selected ~0.7).
- The **ArcFace gate is free and local**, so quality-gating adds negligible cost — the
  spend is purely the extra generations.

---

## Limitations (honest scope)

- **Small, single-condition test set.** Only **3 people**, **1 environment** (forest), **1
  garment**, and **1 shot type** (full-body). The brief asks for graceful degradation across
  **shot types** (close-up vs full-body, frontal vs profile) — *not covered here*. Because every
  shot is full-body, the face is <2% of frame in all cases, so results may not transfer to
  close-ups (where identity is usually easier).
- **Single sample per cell.** Given the model's high run-to-run variance, the baseline/A/B
  comparison is noisy; differences under ~0.05 SSIM-equivalent are within that noise. Repeating
  n≥3 per cell would firm up the conclusions.
- **Metric caveats.** ArcFace is our only reliable automatic signal; the VLM judge saturated and
  is not trustworthy as a gate. Skin-tone ΔE uses a coarse skin patch.
- **Scope.** No shot-type sweep, no face-crop conditioning, no two-stage refinement (all listed
  in *What I'd try next*).

---

## 7. What I'd try next (with more time/credits)

1. **Face-crop conditioning** — pass a tight face crop as an extra reference; the small-
   face structural problem suggests the model isn't "seeing" enough face detail.
2. **Two-stage face refinement** — generate the scene, then inpaint only the face region
   using the crop (fixes small-face without re-rolling the whole image).
3. **Targeted (not blanket) prompting** — only apply the identity description when a first
   pass fails the ArcFace gate, since it helps failures but harms good cases.
4. **A dedicated skin-tone gate** in best-of-N (multi-objective selection: face *and* ΔE).
5. **Replace the VLM judge** with ArcFace-only gating, or a stricter judge prompt, since
   the current judge is non-discriminating.
6. **Repeat-sample the A/B comparison** (n≥3 per cell) to separate real effects from the
   large run-to-run variance.

---

### Reproduce
```bash
pip install -r requirements.txt
echo "OPENROUTER_API_KEY=sk-or-..." > .env
python run_task3.py            # generates + scores baseline/A/B, writes grid+chart
python analyze_failures.py     # builds the failure taxonomy
```
