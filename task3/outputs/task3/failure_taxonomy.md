# Task 3 — Failure-mode taxonomy

Derived from the **baseline** generations (naïve prompt, no identity techniques), scored on ArcFace identity similarity, skin-tone ΔE, face scale, and a VLM-as-judge.

## Failure modes observed

| Failure mode | Definition | # baseline cases |
|---|---|---|
| **IDENTITY_DRIFT** | Face recognizable but averaged/softened toward a generic look (ArcFace < 0.65). | 0 |
| **IDENTITY_LOSS** | Looks like a different person (ArcFace < 0.50). | 1 |
| **SKIN_TONE_SHIFT** | Skin tone drifted noticeably from the reference (ΔE > 8). | 1 |
| **SKIN_TONE_SEVERE** | Severe skin-tone drift (ΔE > 12) — worst on deep skin tones. | 1 |
| **SMALL_FACE_SCALE** | Person small in frame; face occupies <2% of image → identity harder to hold. | 3 |
| **NO_FACE_DETECTED** | Face detector found no face in the output (extreme failure / occlusion). | 0 |
| **METRIC_DISAGREEMENT** | VLM judge says 'same person' (>=4) but ArcFace disagrees (<0.6) — auto-metrics diverge. | 1 |

## Per-image detail

| Person | Strategy | ArcFace | Skin ΔE | VLM | Face % | Failures |
|---|---|---|---|---|---|---|
| mc1_woman_dark | baseline | 0.74 | 9.2 | None | 0.8% | SKIN_TONE_SHIFT, SMALL_FACE_SCALE |
| mc1_woman_dark | strategy_a | 0.79 | 7.8 | 5 | 0.9% | SMALL_FACE_SCALE |
| mc1_woman_dark | strategy_b | 0.78 | 5.4 | 5 | 0.8% | SMALL_FACE_SCALE |
| mc2_woman_light | baseline | 0.45 | 12.8 | 5 | 0.4% | IDENTITY_LOSS, SKIN_TONE_SEVERE, SMALL_FACE_SCALE, METRIC_DISAGREEMENT |
| mc2_woman_light | strategy_a | 0.65 | 7.1 | 5 | 1.1% | SMALL_FACE_SCALE |
| mc2_woman_light | strategy_b | 0.63 | 13.5 | 5 | 0.7% | IDENTITY_DRIFT, SKIN_TONE_SEVERE, SMALL_FACE_SCALE |
| mc3_man_beard | baseline | 0.78 | 6.8 | 5 | 1.0% | SMALL_FACE_SCALE |
| mc3_man_beard | strategy_a | 0.56 | 8.0 | 5 | 0.8% | IDENTITY_DRIFT, SMALL_FACE_SCALE, METRIC_DISAGREEMENT |
| mc3_man_beard | strategy_b | 0.81 | 7.7 | 5 | 1.0% | SMALL_FACE_SCALE |

### Thresholds used

```
{
  "identity_drift": 0.65,
  "identity_loss": 0.5,
  "skin_shift": 8.0,
  "skin_shift_severe": 12.0,
  "small_face": 0.02,
  "vlm_same_min": 4
}
```