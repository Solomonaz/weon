# WEON Technical Task 3 — Improving Human Model Consistency

Exploration of **practical, black-box-only** techniques to keep the generated
person recognizably the *same individual* (face, skin tone, hair, build) across
AI fashion photoshoots.

> Constraint (from the brief): the image model is a closed API. **No fine-tuning.**
> We only pull the levers *around* the model — prompting, input conditioning,
> multi-step pipelines, and verify-and-retry loops.

## Repo layout
```
data/
  models/         3 reference people (deep-skinned woman, light-skinned woman, bearded man)
  environments/   3 scenes (cobblestone, meadow, forest)
  garments/       3 packshots (cargo shorts, sneakers, field jacket)
src/
  openrouter_client.py  black-box wrapper: chat_vision() [VLM] + generate_image()
  identity.py           VLM identity description (Strategy A) + VLM-as-judge (eval)
  metrics.py            LOCAL ArcFace face-similarity + skin-tone CIEDE2000 (no API cost)
outputs/          generated photoshoots + eval artifacts (gitignored raw/)
report/           the written report + curated before/after grids
```

## Models used
| Role | Model | Cost |
|------|-------|------|
| VLM: describe identity + judge | `google/gemma-4-*:free` (fallback chain) | **free tier** |
| Face identity metric | InsightFace `buffalo_l` (ArcFace) — runs locally | **free** |
| Skin-tone metric | CIEDE2000 on detected skin patch — local | **free** |
| Image generation (the black box) | `google/gemini-3.1-flash-image` (Nano Banana 2) — primary; Pro/Lite/GPT-Image selectable for a bake-off | ~sub-cent–$0.06/img |

> **Note:** every image-*generation* model on OpenRouter is paid — there is no
> free image generator. So the VLM/analysis/metrics run on the free tier, and
> only the actual photoshoot generations consume the $20 credit pool.

## Setup
```bash
pip install -r requirements.txt
echo "OPENROUTER_API_KEY=sk-or-..." > .env
```

## Method (6 phases)
1. **Reproduce & categorize failures** — naïve baseline generations → taxonomy
   (identity drift, skin-tone shift, hair change, body distortion, small-face
   degradation, off-frontal degradation).
2. **Measuring stick** — ArcFace cosine + skin ΔE (local) + VLM-as-judge (free).
   Validated: same person = 1.0, different people < 0.1.
3. **Strategy A — Prompt + input conditioning:** VLM-derived identity prompt with
   anti-beautification negatives; face-crop + full-body reference conditioning.
4. **Strategy B — Pipeline + verify-and-retry:** scene→face-refinement two-stage;
   best-of-N with automatic ArcFace selection; retry when score < threshold.
5. **Evaluate** — before/after grids + similarity charts on ~5–10 cases across
   all 3 people and shot types; note where auto-metrics disagree with the eye.
6. **Robustness & cost** — behaviour across skin tones / poses; per-image cost.

## Running
```bash
cd task3                    # run from inside task3/ (paths are relative)
pip install -r requirements.txt
# API key is read from the repo-root .env (../.env)
python run_task3.py         # generate baseline/A/B for all people, score, emit grid+chart+results
python analyze_failures.py  # build the failure taxonomy from results.json
python make_report_docx.py  # build report/Task3_Report.docx from the report + images
```
`run_task3.py` emits `outputs/task3/{comparison_grid.png, similarity_chart.png, results.json}`.
Select a different image model with `IMAGE_MODEL` (e.g. `IMAGE_MODEL=nb_pro`).

## Status — Task 3 complete
- [x] Black-box wrapper (Nano Banana 2 + VLM), image downscaling, model fallbacks
- [x] Metric harness built & validated (ArcFace + skin ΔE) + VLM-as-judge
- [x] Failure taxonomy (`analyze_failures.py`)
- [x] Two strategies: A (identity prompt) and B (best-of-N + identity-gated retry)
- [x] Real generations on all 3 people, scored; before/after grid + chart + results
- [x] Report (`report/REPORT.md` + `report/Task3_Report.docx`) with before/after evidence
