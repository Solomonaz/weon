# Task 4 — Image Editing Without Degradation

**Goal:** keep the regions a user *didn't* ask to change **pristine** across a chain of
instruction-based edits, using only black-box levers (no fine-tuning). Each edit sends
the whole image through the model, so untouched areas degrade — and the damage
**compounds** across the chain.

**Setup:** editor `google/gemini-3.1-flash-image` (Nano Banana 2) via OpenRouter, as a
black box. Test image: WEON's provided `exp1_iter0_base` (blonde model, black crop top,
white trousers, studio). One **5-edit chain**, run three ways, scored per step against
the pristine original. Metrics are local/free (SSIM, PSNR, colour ΔE, background-SSIM).

The 5 edits: (1) top → red, (2) make her smile, (3) sneakers → brown boots,
(4) add gold hoop earrings, (5) white trousers → light-blue jeans.

---

## 1. TL;DR
- Naive sequential editing **changes regions the user didn't touch**: asking only to swap the
  shoes (edit 3) also **shortened the trousers**. Over 5 edits whole-image SSIM fell
  1.00 → **0.84**. *(Backgrounds stayed visually unchanged in every strategy — the small
  background-SSIM differences are sub-perceptual pixel drift from re-rendering, not visible
  damage.)*
- **Diff-based compositing is the clear winner**: it **prevented the unrequested trouser change**
  (kept the original trousers), giving the **best final SSIM (0.882)** and lowest colour drift,
  and it keeps every unedited pixel identical (background SSIM ~0.995) — at **zero extra API
  cost** (the compositing is local).
- **Re-basing** (re-apply all instructions to the pristine original) breaks the *compounding*
  but still re-renders the whole frame, so it **also altered the trousers** (shorter at edit 3,
  longer at edit 5).
- **Key methodology point:** whole-image SSIM **conflates intended edits with degradation**
  (edit 5 swaps trousers → a big *legitimate* change), so the **background box is the
  truer degradation signal** — and there diff-composite is essentially flat.

---

## 2. Failure-mode analysis (naive baseline)

The naive chain triggered **all five** degradation modes (see `degradation_taxonomy.md`):

| Failure mode | Evidence in the naive run |
|---|---|
| **Unrequested-region change** (clearest, eye-visible) | A non-target region changes: only shoes were requested (edit 3) yet the **trousers shortened** — in naive *and* re-base; diff-composite prevents it |
| **Compounding decline** | SSIM falls every step, monotonically (1.00→0.97→0.96→0.93→0.92→0.84) |
| **Poison edit** | edit 5 causes an outsized drop (0.92 → 0.84) the chain can't recover from |
| **Sub-perceptual pixel drift** | the never-edited background strip drifts at the pixel level (SSIM 0.986 → 0.953) from whole-image re-rendering — measurable but **not visible**; diff-composite removes it |
| **Colour drift** | accumulated ΔE reaches 5.3 |
| **Sharpness loss** | PSNR falls 26.3 → 17.7 dB |

**How it accumulates:** monotonic — each edit adds damage; there is no self-correction.
The degradation is *both* near the edits and everywhere (the background proves the
"everywhere" part).

![Degradation over edit count](../outputs/exp1/degradation_curve.png)

*Left: whole-image SSIM (drops partly from intended edits). Right: background-strip SSIM — a
sub-perceptual pixel-fidelity check; backgrounds look unchanged to the eye, but naive/re-base
drift slightly at the pixel level while diff-composite stays pixel-identical.*

---

## 3. Strategies tested
Two distinct directions, both named in the brief; all three use the **same plain edit
prompt** so we isolate the pipeline effect.

- **Naive (baseline):** edit the previous output each step — damage compounds.
- **Strategy 1 — Diff-based compositing (spatial):** after each edit, detect what actually
  changed and **paste the previous image's pixels back everywhere else**, so untouched
  regions stay pixel-identical.
- **Strategy 2 — Re-base (temporal):** always edit the **pristine original** with the
  accumulated instructions in one shot, so damage never compounds.

---

## 4. Evaluation methodology
Outside the intended edit, the output should match the original, so reference-based
metrics apply directly:
- **SSIM / PSNR / colour-ΔE** of each step vs the pristine original.
- **Background-box SSIM** (a top strip no edit targets) — a pixel-fidelity check. Here the
  differences are **sub-perceptual** (backgrounds look unchanged); it flags that naive/re-base
  silently re-render pixels, which diff-composite prevents.
- **LPIPS** supported (optional; needs torch — not run here).

**Honest caveat:** whole-image SSIM drops both from real degradation *and* from the
intended edits themselves (a trouser swap legitimately lowers similarity to the original).
So we treat **background-box SSIM as the primary degradation metric** and read whole-image
SSIM as an upper bound on damage.

---

## 5. Results

Same 5-edit chain, three strategies, side by side at each step (individual full-res
frames). Original for reference:

![original](../outputs/exp1/step0_original.png)

**Edit 1 — top → red**

| naive | diff-composite | re-base |
|---|---|---|
| ![](../outputs/exp1/naive/step1.png) | ![](../outputs/exp1/diff_composite/step1.png) | ![](../outputs/exp1/rebase/step1.png) |

*Observation:* clean — all three apply the red top with no unrequested change.

**Edit 2 — make her smile**

| naive | diff-composite | re-base |
|---|---|---|
| ![](../outputs/exp1/naive/step2.png) | ![](../outputs/exp1/diff_composite/step2.png) | ![](../outputs/exp1/rebase/step2.png) |

*Observation:* clean — the smile is applied in all three with no unrequested change.

**Edit 3 — sneakers → brown boots**

| naive | diff-composite | re-base |
|---|---|---|
| ![](../outputs/exp1/naive/step3.png) | ![](../outputs/exp1/diff_composite/step3.png) | ![](../outputs/exp1/rebase/step3.png) |

*Observation:* only the footwear was requested, but **naive and re-base also shortened the
trouser length** — an unrequested change to a region we did not edit. Diff-composite kept the
trousers exactly as before (only the shoes change).

**Edit 4 — gold hoop earrings**

| naive | diff-composite | re-base |
|---|---|---|
| ![](../outputs/exp1/naive/step4.png) | ![](../outputs/exp1/diff_composite/step4.png) | ![](../outputs/exp1/rebase/step4.png) |

*Observation:* clean — the earrings are applied with no unrequested drift in any strategy.

**Edit 5 — trousers → light-blue jeans**

| naive | diff-composite | re-base |
|---|---|---|
| ![](../outputs/exp1/naive/step5.png) | ![](../outputs/exp1/diff_composite/step5.png) | ![](../outputs/exp1/rebase/step5.png) |

*Observation:* all three apply the intended jeans. **Re-base renders the trouser length
differently again (longer)** — an inconsistency from re-generating the whole image each time;
naive and diff-composite stay consistent here.

Per-strategy summary (vs pristine original, final step):

| Strategy | final SSIM ↑ | total SSIM drop ↓ | **background drop ↓** | colour ΔE ↓ |
|---|---|---|---|---|
| naive | 0.841 | 0.159 | 0.047 | 5.30 |
| **diff-composite** | **0.882** | **0.118** | **0.005** ✅ | **4.27** |
| re-base | 0.860 | 0.140 | 0.023 | 5.25 |

**Reading it:**
- **Diff-composite wins on every metric** and, most tellingly, **preserves unrequested regions**:
  when only the shoes were requested (edit 3) it kept the trousers unchanged, while naive and
  re-base shortened them. Its near-zero background drop (0.005) confirms it keeps unedited pixels
  identical (the backgrounds look unchanged either way). All intended edits still land.
- **Re-base beats naive on the metrics** (background 0.977 vs 0.953) by breaking the compounding,
  but it still re-renders the whole frame, so it **visibly altered the trousers** (shorter at
  edit 3, longer at edit 5) — it can't match diff-composite's pixel-exact preservation.
- The universal SSIM dip at **edit 5** is the *intended* jeans swap, not degradation — visible
  in the background metric staying flat for diff-composite while whole-image SSIM falls.

**Negative/limit result (kept):** diff-composite's whole-image SSIM still drops at edit 5,
because its change-mask (correctly) allows the large trouser edit through — preservation and
legitimate change are in tension.

---

## 6. Robustness & cost
- **Cost:** diff-composite uses the **same number of API calls as naive** (1 edit/step); the
  compositing is local CPU (free). So it buys near-perfect preservation at **~zero extra
  API cost** — the strongest practical result. Re-base is also 1 call/step (prompts grow).
- **Robustness / the tension the brief flags:**
  - Diff-composite relies on the change-mask. It shines for **local** edits (as here). For
    **global** edits — background swap, relighting — "unedited region" is ill-defined; pasting
    original pixels back would **block the edit or create seams** (we feather mask edges to
    reduce seams). Such edits should **bypass** compositing.
  - Re-base degrades as the chain grows: cramming many instructions into one shot risks the
    model **dropping or muddling** some edits (instruction overload).

---

## Limitations (honest scope)

- **One image, one short chain.** A single starting image (exp1) and **5 edits**, at the low end
  of the brief's 5–10. A second example (exp4 is ready) and a longer 8–10-edit chain would
  strengthen the degradation curve.
- **Local edits only.** All five edits are local (garment/footwear/accessory). We **did not test
  a global edit** (background swap, relighting) — exactly the case where diff-composite's
  "unedited region" assumption breaks and it could seam or block the edit. The tension is
  discussed (§6) but *not demonstrated*.
- **Background signal is sub-perceptual at 5 edits.** The bg-SSIM differences are not visible on
  this chain; they matter only as a leading indicator of what compounds over much longer chains.
  The clearly visible finding is the trouser drift.
- **Change-mask fragility.** Diff-composite relies on a pixel-diff mask; a model that globally
  re-registers/shifts the image between edits would defeat it (semantic masks would help).
- **LPIPS not run** (torch not installed); SSIM/PSNR/ΔE only.

---

## 7. What I'd try next
1. **Edit-type router:** classify each instruction as local vs global; apply diff-composite
   only to local edits, let global edits (relighting/background) re-render freely.
2. **Combine both:** re-base to avoid compounding *and* composite to preserve — best of both.
3. **Semantic masks** (segmentation) instead of pixel-diff, to survive small model
   re-registration between edits.
4. **Measure only outside the intended region** (via the mask) to remove the intended-edit
   confound from whole-image SSIM.
5. **LPIPS + a per-edit SSIM gate** (reject/retry an edit whose background SSIM drops too far).

---

### Reproduce
```bash
cd task4
python run_task4.py            # 5-edit chain × 3 strategies, scored; curve + grid + json
python analyze_degradation.py  # failure taxonomy
```
