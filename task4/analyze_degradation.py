"""
Task 4 - Step 1: Degradation failure analysis / taxonomy.

Reads the results produced by run_task4.py (outputs/<case>/results.json) and
characterizes the degradation the brief asks about:
  - what degrades (structure/texture, colour, sharpness, background)
  - where (whole-image vs a background box the edits never touch)
  - how it accumulates (linear? monotonic? does one bad edit poison the rest?)
  - how each strategy (naive / diff-composite / re-base) compares

Emits, per case:
  outputs/<case>/degradation_taxonomy.md    <- paste into the report
  outputs/<case>/degradation_taxonomy.json

No API calls, no cost. Run after run_task4.py:   python analyze_degradation.py
"""
import json
from pathlib import Path

OUTROOT = Path("outputs")

# thresholds for tagging (documented in the report)
TH = {
    "poison_drop": 0.08,     # a single-step SSIM drop this big = a "poison" edit
    "bg_degrade":  0.02,     # bg SSIM below 1-this = unintended background degradation
    "color_shift": 3.0,      # accumulated color ΔE above this = notable colour drift
    "sharp_drop":  2.0,      # PSNR fall (dB) across chain above this = sharpness loss
}

TAX_DESC = {
    "COMPOUNDING_DECLINE": "SSIM falls step after step — damage accumulates across the chain.",
    "POISON_EDIT":         "One edit causes an outsized SSIM drop the chain never recovers from.",
    "BACKGROUND_DEGRADE":  "The never-edited background box loses SSIM — pure unintended degradation.",
    "COLOR_DRIFT":         "Colour (CIEDE2000) drifts progressively from the original.",
    "SHARPNESS_LOSS":      "PSNR falls across the chain — global softening / detail loss.",
}


def series(rows, key):
    """metric series with an implicit perfect step 0 (original == original)."""
    base = {"ssim": 1.0, "bg_ssim": 1.0, "color_delta": 0.0,
            "psnr": 99.0}.get(key, None)
    vals = [base] if base is not None else []
    return vals + [r.get(key) for r in rows]


def analyze_strategy(rows):
    ss = series(rows, "ssim")
    bg = series(rows, "bg_ssim")
    cd = series(rows, "color_delta")
    ps = series(rows, "psnr")
    deltas = [ss[i-1] - ss[i] for i in range(1, len(ss))]
    max_drop = max(deltas) if deltas else 0.0
    worst_edit = (deltas.index(max_drop) + 1) if deltas else None
    monotonic = all(d >= -1e-6 for d in deltas)         # never improves = pure decline
    return {
        "final_ssim": ss[-1],
        "min_ssim": min(ss),
        "total_ssim_drop": ss[0] - ss[-1],
        "max_single_step_drop": max_drop,
        "worst_edit": worst_edit,
        "monotonic_decline": monotonic,
        "final_bg_ssim": bg[-1],
        "bg_drop": bg[0] - bg[-1],
        "final_color_delta": cd[-1],
        "psnr_drop": (ps[0] - ps[-1]) if ps[-1] else None,
    }


def tag_naive(a):
    tags = []
    if a["monotonic_decline"] and a["total_ssim_drop"] > 0.02:
        tags.append("COMPOUNDING_DECLINE")
    if a["max_single_step_drop"] >= TH["poison_drop"]:
        tags.append("POISON_EDIT")
    if a["bg_drop"] >= TH["bg_degrade"]:
        tags.append("BACKGROUND_DEGRADE")
    if a["final_color_delta"] >= TH["color_shift"]:
        tags.append("COLOR_DRIFT")
    if a["psnr_drop"] and a["psnr_drop"] >= TH["sharp_drop"]:
        tags.append("SHARPNESS_LOSS")
    return tags or ["OK"]


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def analyze_case(case_dir: Path):
    res = json.loads((case_dir / "results.json").read_text())
    strat = res["strategies"]
    per = {s: analyze_strategy(rows) for s, rows in strat.items()}
    naive_tags = tag_naive(per["naive"]) if "naive" in per else []

    # console
    print(f"\n=== case {case_dir.name} ===")
    print(f"{'strategy':16s} {'final_ssim':>10s} {'total_drop':>10s} "
          f"{'bg_drop':>8s} {'colorΔE':>8s} {'poison@':>8s}")
    for s, a in per.items():
        print(f"{s:16s} {fmt(a['final_ssim']):>10s} {fmt(a['total_ssim_drop']):>10s} "
              f"{fmt(a['bg_drop']):>8s} {fmt(a['final_color_delta'],2):>8s} "
              f"{'edit'+str(a['worst_edit']) if a['max_single_step_drop']>=TH['poison_drop'] else '-':>8s}")
    print("naive failure modes:", ", ".join(naive_tags))

    # markdown taxonomy
    md = [f"# Task 4 — Degradation taxonomy (case {case_dir.name})\n",
          "Derived from the **naive** (chained) baseline, scored per edit against the "
          "pristine original.\n",
          "## Failure modes observed (naive baseline)\n",
          "| Failure mode | Definition | Present? |", "|---|---|---|"]
    for name, desc in TAX_DESC.items():
        md.append(f"| **{name}** | {desc} | {'yes' if name in naive_tags else 'no'} |")

    n = per.get("naive", {})
    md += ["\n## How it accumulates\n",
           f"- Total SSIM drop over the chain: **{fmt(n.get('total_ssim_drop'))}** "
           f"(1.0 → {fmt(n.get('final_ssim'))}).",
           f"- Decline is {'**monotonic** (never recovers) — classic compounding' if n.get('monotonic_decline') else 'non-monotonic'}.",
           f"- Biggest single-edit drop: **{fmt(n.get('max_single_step_drop'))}** at "
           f"**edit {n.get('worst_edit')}** "
           f"{'→ a POISON edit the chain never recovers from' if n.get('max_single_step_drop',0)>=TH['poison_drop'] else ''}.",
           f"- Background box (never edited) lost **{fmt(n.get('bg_drop'))}** SSIM = "
           f"pure unintended degradation.",
           f"- Accumulated colour drift: **{fmt(n.get('final_color_delta'),2)}** ΔE.\n",
           "## Strategy comparison (final step)\n",
           "| Strategy | final SSIM ↑ | total drop ↓ | bg drop ↓ | colour ΔE ↓ |",
           "|---|---|---|---|---|"]
    for s, a in per.items():
        md.append(f"| {s} | {fmt(a['final_ssim'])} | {fmt(a['total_ssim_drop'])} | "
                  f"{fmt(a['bg_drop'])} | {fmt(a['final_color_delta'],2)} |")
    # verdict
    best = max(per.items(), key=lambda kv: kv[1]["final_ssim"])[0]
    md.append(f"\n**Best preservation:** `{best}` (highest final SSIM). "
              f"See `degradation_curve.png` and `step_grid.png` for the visuals.")
    md.append("\n### Thresholds used\n```\n" + json.dumps(TH, indent=2) + "\n```")

    (case_dir / "degradation_taxonomy.md").write_text("\n".join(md), encoding="utf-8")
    (case_dir / "degradation_taxonomy.json").write_text(
        json.dumps({"per_strategy": per, "naive_tags": naive_tags}, indent=2))
    print(f"wrote {case_dir/'degradation_taxonomy.md'}")


def main():
    cases = [d for d in OUTROOT.iterdir() if (d / "results.json").exists()] \
        if OUTROOT.exists() else []
    if not cases:
        print("No outputs/<case>/results.json found. Run run_task4.py first.")
        return
    for c in sorted(cases):
        analyze_case(c)


if __name__ == "__main__":
    main()
