"""
Task 3 - Step 1: Failure-mode analysis / taxonomy.

Reads the results table produced by run_task3.py and tags every generation with
the identity failure modes it exhibits, using explicit, defensible thresholds.
Emits:
  outputs/task3/failure_taxonomy.md    <- paste into the report
  outputs/task3/failure_taxonomy.json  <- machine-readable

This does NOT call the paid API. It only reads existing output images + scores,
plus one extra local signal (face scale) via InsightFace to catch small-face
degradation. Run it yourself after run_task3.py:

    python analyze_failures.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "src")

RESULTS = Path("outputs/task3/results.json")

# ---- Failure-mode thresholds (tune to taste; documented in the report) ------
TH = {
    "identity_drift":   0.65,   # ArcFace < this = recognizable but drifting
    "identity_loss":    0.50,   # ArcFace < this = reads as a different person
    "skin_shift":       8.0,    # skin ΔE > this = noticeable tone shift
    "skin_shift_severe":12.0,   # skin ΔE > this = severe
    "small_face":       0.02,   # face bbox area / image area < this = small in frame
    "vlm_same_min":     4,      # VLM score >= this means VLM calls it "same person"
}

TAXONOMY_DESC = {
    "IDENTITY_DRIFT":      "Face recognizable but averaged/softened toward a generic look (ArcFace < 0.65).",
    "IDENTITY_LOSS":       "Looks like a different person (ArcFace < 0.50).",
    "SKIN_TONE_SHIFT":     "Skin tone drifted noticeably from the reference (ΔE > 8).",
    "SKIN_TONE_SEVERE":    "Severe skin-tone drift (ΔE > 12) — worst on deep skin tones.",
    "SMALL_FACE_SCALE":    "Person small in frame; face occupies <2% of image → identity harder to hold.",
    "NO_FACE_DETECTED":    "Face detector found no face in the output (extreme failure / occlusion).",
    "METRIC_DISAGREEMENT": "VLM judge says 'same person' (>=4) but ArcFace disagrees (<0.6) — auto-metrics diverge.",
}


def face_area_fraction(img_path: str):
    """Return detected face-box area as a fraction of the whole image, or None."""
    try:
        from metrics import _largest_face
        from PIL import Image
        f = _largest_face(img_path)
        if f is None:
            return None
        x1, y1, x2, y2 = f.bbox
        fa = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
        w, h = Image.open(img_path).size
        return float(fa / (w * h + 1e-9))
    except Exception:
        return None


def tag_failures(r: dict) -> list[str]:
    tags = []
    fs = r.get("face_sim")
    de = r.get("skin_de")
    vlm = r.get("vlm_score")
    scale = r.get("face_area_frac")

    if fs is None:
        tags.append("NO_FACE_DETECTED")
    else:
        if fs < TH["identity_loss"]:
            tags.append("IDENTITY_LOSS")
        elif fs < TH["identity_drift"]:
            tags.append("IDENTITY_DRIFT")

    if de is not None:
        if de > TH["skin_shift_severe"]:
            tags.append("SKIN_TONE_SEVERE")
        elif de > TH["skin_shift"]:
            tags.append("SKIN_TONE_SHIFT")

    if scale is not None and scale < TH["small_face"]:
        tags.append("SMALL_FACE_SCALE")

    if (vlm is not None and fs is not None
            and vlm >= TH["vlm_same_min"] and fs < 0.60):
        tags.append("METRIC_DISAGREEMENT")

    return tags or ["OK"]


def main():
    if not RESULTS.exists():
        print(f"ERROR: {RESULTS} not found. Run run_task3.py first.")
        sys.exit(1)
    rows = json.loads(RESULTS.read_text())

    # enrich with face-scale signal (local, no API)
    for r in rows:
        r["face_area_frac"] = face_area_fraction(r["out_path"])
        r["failures"] = tag_failures(r)

    # ---- console table ----
    print(f"\n{'person':16s} {'strategy':11s} {'face':>5s} {'skinΔE':>7s} "
          f"{'vlm':>3s} {'face%':>6s}  failures")
    print("-" * 90)
    for r in rows:
        fs = "—" if r["face_sim"] is None else f"{r['face_sim']:.2f}"
        de = "—" if r["skin_de"] is None else f"{r['skin_de']:.1f}"
        sc = "—" if r["face_area_frac"] is None else f"{r['face_area_frac']*100:.1f}"
        person = Path(r["person"]).stem
        print(f"{person:16s} {r['strategy']:11s} {fs:>5s} {de:>7s} "
              f"{str(r['vlm_score']):>3s} {sc:>6s}  {', '.join(r['failures'])}")

    # ---- taxonomy roll-up (baseline = the unmitigated failure picture) ----
    from collections import Counter
    base = [r for r in rows if r["strategy"] == "baseline"]
    counts = Counter(t for r in base for t in r["failures"] if t != "OK")

    md = ["# Task 3 — Failure-mode taxonomy\n",
          "Derived from the **baseline** generations (naïve prompt, no identity "
          "techniques), scored on ArcFace identity similarity, skin-tone ΔE, "
          "face scale, and a VLM-as-judge.\n",
          "## Failure modes observed\n",
          "| Failure mode | Definition | # baseline cases |",
          "|---|---|---|"]
    for name, desc in TAXONOMY_DESC.items():
        md.append(f"| **{name}** | {desc} | {counts.get(name, 0)} |")
    md.append("\n## Per-image detail\n")
    md.append("| Person | Strategy | ArcFace | Skin ΔE | VLM | Face % | Failures |")
    md.append("|---|---|---|---|---|---|---|")
    for r in rows:
        fs = "—" if r["face_sim"] is None else f"{r['face_sim']:.2f}"
        de = "—" if r["skin_de"] is None else f"{r['skin_de']:.1f}"
        sc = "—" if r["face_area_frac"] is None else f"{r['face_area_frac']*100:.1f}%"
        md.append(f"| {Path(r['person']).stem} | {r['strategy']} | {fs} | {de} "
                  f"| {r['vlm_score']} | {sc} | {', '.join(r['failures'])} |")
    md.append("\n### Thresholds used\n")
    md.append("```\n" + json.dumps(TH, indent=2) + "\n```")

    out_md = RESULTS.parent / "failure_taxonomy.md"
    out_json = RESULTS.parent / "failure_taxonomy.json"
    out_md.write_text("\n".join(md), encoding="utf-8")
    out_json.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out_md}\nwrote {out_json}")


if __name__ == "__main__":
    main()
