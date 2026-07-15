# Task 4 — Degradation taxonomy (case exp1)

Derived from the **naive** (chained) baseline, scored per edit against the pristine original.

## Failure modes observed (naive baseline)

| Failure mode | Definition | Present? |
|---|---|---|
| **COMPOUNDING_DECLINE** | SSIM falls step after step — damage accumulates across the chain. | yes |
| **POISON_EDIT** | One edit causes an outsized SSIM drop the chain never recovers from. | yes |
| **BACKGROUND_DEGRADE** | The never-edited background box loses SSIM — pure unintended degradation. | yes |
| **COLOR_DRIFT** | Colour (CIEDE2000) drifts progressively from the original. | yes |
| **SHARPNESS_LOSS** | PSNR falls across the chain — global softening / detail loss. | yes |

## How it accumulates

- Total SSIM drop over the chain: **0.159** (1.0 → 0.841).
- Decline is **monotonic** (never recovers) — classic compounding.
- Biggest single-edit drop: **0.082** at **edit 5** → a POISON edit the chain never recovers from.
- Background box (never edited) lost **0.047** SSIM = pure unintended degradation.
- Accumulated colour drift: **5.30** ΔE.

## Strategy comparison (final step)

| Strategy | final SSIM ↑ | total drop ↓ | bg drop ↓ | colour ΔE ↓ |
|---|---|---|---|---|
| naive | 0.841 | 0.159 | 0.047 | 5.30 |
| diff_composite | 0.882 | 0.118 | 0.005 | 4.27 |
| rebase | 0.860 | 0.140 | 0.023 | 5.25 |

**Best preservation:** `diff_composite` (highest final SSIM). See `degradation_curve.png` and `step_grid.png` for the visuals.

### Thresholds used
```
{
  "poison_drop": 0.08,
  "bg_degrade": 0.02,
  "color_shift": 3.0,
  "sharp_drop": 2.0
}
```