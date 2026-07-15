# WEON Task 4 — Image Editing Without Degradation

Keep **unedited regions pristine** across a chain of instruction-based edits, using
only black-box levers (no fine-tuning). Each edit sends the whole image through the
model, so untouched areas degrade and the damage **compounds** across the chain.

## Approach
Run one 5-edit chain three ways and measure degradation against the pristine original:

| Strategy | Dimension attacked | Idea |
|----------|-------------------|------|
| **naive** (baseline) | — | edit the previous output each step (damage compounds) |
| **diff-composite** | spatial | after each edit, paste the previous image's pixels back everywhere the edit didn't change → untouched regions stay pixel-identical |
| **re-base** | temporal | always edit the **pristine original** with the accumulated instructions in one shot → damage never compounds |

Both strategies are named directly in the Task 4 brief. All three use the **same plain
edit prompt** — only the pipeline differs — so we isolate the pipeline effect.

## Measurement
Outside the intended edit, the output should match the original, so reference-based
metrics apply directly (brief's guidance):
- **SSIM / PSNR / color-ΔE** of each step vs the pristine original
- **background-box SSIM** (a region no edit targets) = *pure* unintended degradation
- **LPIPS** (optional, needs torch)
- Key artifact: the **degradation-over-edit-count curve**.

## Layout
```
task4/
  data/        exp1_iter0_base.jpg, exp4_iter0_base.jpg   (WEON provided starting images)
  src/
    edit_ops.py        black-box edit + diff mask + composite-preserve
    degrade_metrics.py  SSIM / PSNR / color / bg-SSIM / (LPIPS)
    chains.py          naive / diff_composite / rebase chain runners
  run_task4.py         driver -> degradation_curve.png, step_grid.png, results.json
  outputs/     (created on run)
  report/      (report goes here)
```

## Run
```bash
cd task4              # run from inside task4/ (paths are relative)
python run_task4.py
```
Self-contained: `src/openrouter_client.py` is included; the API key is read from the
repo-root `.env` (found automatically). Deps are the same as Task 3
(`pip install -r ../task3/requirements.txt`).
Edit `CASES` in `run_task4.py` to add the 2nd example (`exp4`); edit `INSTRUCTIONS`
to change the edit chain. Cost ≈ 15 edits per case (~$1 at ~$0.07/edit).

## Status
- [x] Provided starting images fetched
- [x] Edit-chain runner, diff-composite + re-base strategies, metric harness, driver
- [ ] Run chains, tune diff threshold, build report  ← you run `run_task4.py`
