#!/usr/bin/env python3
"""Score review annotations against the model's original candidate order."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review_app import DEFAULT_ANNOTATIONS, DEFAULT_PREDICTIONS, FIELDS, build_items


def rate(rows, metric):
    n = len(rows)
    hits = sum(int(r[metric]) for r in rows)
    weighted_n = sum(r["weight"] for r in rows)
    weighted_hits = sum(r["weight"] * int(r[metric]) for r in rows)
    return {
        "unique": {"hits": hits, "n": n, "rate": hits / n if n else None},
        "admission_weighted": {
            "hits": weighted_hits, "n": weighted_n,
            "rate": weighted_hits / weighted_n if weighted_n else None,
        },
    }


def rounded_count(n, fraction):
    return int(n * fraction + 0.5)


def score(annotations_path, predictions_path=DEFAULT_PREDICTIONS, require_complete=False):
    with open(predictions_path, encoding="utf-8") as f:
        predictions = json.load(f)
    items = build_items(predictions_path)
    by_id = {item["item_id"]: item for item in items}
    first = {}
    for record in predictions:
        first.setdefault(record["diagnosis"], record)

    with open(annotations_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or any(field not in reader.fieldnames for field in FIELDS):
            raise ValueError("Annotation CSV is missing required columns.")
        annotations = list(reader)

    seen = set()
    reviewed = []
    for row in annotations:
        item_id = row["item_id"]
        if item_id not in by_id or item_id in seen:
            raise ValueError(f"Unknown or duplicate item_id: {item_id}")
        seen.add(item_id)
        item = by_id[item_id]
        order = [c["code"] for c in item["candidates"]]
        if row["raw_diagnosis"] != item["raw_diagnosis"]:
            raise ValueError(f"{item_id}: diagnosis does not match predictions.")
        if row["admission_count"] != str(item["admission_count"]):
            raise ValueError(f"{item_id}: admission count does not match predictions.")
        if row["display_order"] != ";".join(order):
            raise ValueError(f"{item_id}: displayed candidates do not match predictions.")
        if row["none_correct"] not in ("true", "false"):
            raise ValueError(f"{item_id}: invalid none_correct value.")
        selected = row["selected_codes"].split(";") if row["selected_codes"] else []
        none = row["none_correct"] == "true"
        if len(set(selected)) != len(selected) or any(c not in order for c in selected):
            raise ValueError(f"{item_id}: invalid selected codes.")
        if none and selected:
            raise ValueError(f"{item_id}: selected codes conflict with none_correct.")
        if not selected and not none:
            continue
        ranked = sorted(first[item["raw_diagnosis"]]["predictions"], key=lambda p: p["rank"])[:5]
        top_codes = [p["icd9_code"] for p in ranked]
        reviewed.append({
            "item_id": item_id,
            "weight": item["admission_count"],
            "score": float(ranked[0]["score"]),
            "top1": top_codes[0] in selected,
            "top5": bool(set(top_codes) & set(selected)),
            "raw_diagnosis": item["raw_diagnosis"],
            "top1_code": ranked[0]["icd9_code"],
            "top1_title": ranked[0]["title"],
            "selected_codes": [
                {"code": c, "title": next(p["title"] for p in ranked if p["icd9_code"] == c)}
                for c in selected
            ],
            "none_correct": none,
        })

    if not reviewed:
        raise ValueError("No completed review annotations found.")
    missing = len(items) - len(reviewed)
    if require_complete and missing:
        raise ValueError(f"{missing} of {len(items)} items have not been reviewed.")

    # Stable sort: equal scores retain the original order of first appearance.
    ranked_items = sorted(reviewed, key=lambda r: -r["score"])
    confidence = {}
    total_weight = sum(r["weight"] for r in reviewed)
    for percent in (25, 50, 75):
        fraction = percent / 100
        count = rounded_count(len(ranked_items), fraction)
        high, low = ranked_items[:count], ranked_items[count:]

        target = rounded_count(total_weight, fraction)
        weighted_count = 0
        accumulated = 0
        while weighted_count < len(ranked_items) and accumulated < target:
            accumulated += ranked_items[weighted_count]["weight"]
            weighted_count += 1
        whigh, wlow = ranked_items[:weighted_count], ranked_items[weighted_count:]

        confidence[str(percent)] = {
            "cutoff": high[-1]["score"] if high else None,
            "highest": rate(high, "top1"),
            "remaining": rate(low, "top1"),
            "tie_at_cutoff": bool(high and low and high[-1]["score"] == low[0]["score"]),
            "weighted_selection": {
                "cutoff": whigh[-1]["score"] if whigh else None,
                "highest": rate(whigh, "top1")["admission_weighted"],
                "remaining": rate(wlow, "top1")["admission_weighted"],
            },
        }

    rejected = [
        {
            "item_id": r["item_id"],
            "raw_diagnosis": r["raw_diagnosis"],
            "top1_code": r["top1_code"],
            "top1_title": r["top1_title"],
            "top1_score": r["score"],
            "selected_codes": r["selected_codes"],
            "none_correct": r["none_correct"],
        }
        for r in ranked_items if not r["top1"]
    ][:10]

    return {
        "annotations_file": Path(annotations_path).name,
        "predictions_file": Path(predictions_path).name,
        "denominator": len(reviewed),
        "total_unique_items": len(items),
        "reviewed_unique_items": len(reviewed),
        "unreviewed_unique_items": missing,
        "reviewed_admissions": total_weight,
        "complete": missing == 0,
        "definitions": {
            "confidence": "Score of the model's first candidate.",
            "subset_size": "Fraction of reviewed items, rounded to nearest integer (half up). Ties retain first-appearance order.",
            "weighted_selection": "Highest-scoring whole items accumulated until the admission-weighted target is reached.",
        },
        "top1_acceptance": rate(reviewed, "top1"),
        "top5_acceptance": rate(reviewed, "top5"),
        "confidence": confidence,
        "highest_scoring_rejected_top1": rejected,
    }


def fmt(x):
    if x["rate"] is None:
        return "N/A (0/0)"
    return f'{x["rate"]:.2%} ({x["hits"]}/{x["n"]})'


def print_report(result):
    print(f'Reviewed: {result["reviewed_unique_items"]}/{result["total_unique_items"]} unique diagnoses '
          f'({result["reviewed_admissions"]} admissions); unreviewed: {result["unreviewed_unique_items"]}')
    if not result["complete"]:
        print("Partial review: metrics use completed annotations only.")
    for key, label in [("top1_acceptance", "Top-1 acceptance"), ("top5_acceptance", "Top-5 acceptance")]:
        m = result[key]
        print(f'{label}: unique {fmt(m["unique"])}; admission-weighted {fmt(m["admission_weighted"])}')
    for percent, m in result["confidence"].items():
        cutoff = f'{m["cutoff"]:.4f}' if m["cutoff"] is not None else "N/A"
        print(f'Highest {percent}% (cutoff {cutoff}): unique {fmt(m["highest"]["unique"])}; '
              f'admission-weighted {fmt(m["highest"]["admission_weighted"])}')
        print(f'  Remaining {100-int(percent)}%: unique {fmt(m["remaining"]["unique"])}; '
              f'admission-weighted {fmt(m["remaining"]["admission_weighted"])}')
        w = m["weighted_selection"]
        wc = f'{w["cutoff"]:.4f}' if w["cutoff"] is not None else "N/A"
        print(f'  Admission-weighted selection (cutoff {wc}): highest {fmt(w["highest"])}; '
              f'remaining {fmt(w["remaining"])}')
    print("Highest-scoring items whose first candidate was not accepted:")
    for r in result.get("highest_scoring_rejected_top1", []):
        accepted = "none_correct" if r["none_correct"] else "; ".join(
            f'{c["code"]} {c["title"]}' for c in r["selected_codes"]
        )
        print(f'  {r["item_id"]} | {r["raw_diagnosis"]} | {r["top1_code"]} {r["top1_title"]} | '
              f'{r["top1_score"]:.4f} | accepted: {accepted}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output", type=Path, help="Optional path to save metrics as JSON")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    try:
        result = score(args.annotations, args.predictions, args.require_complete)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print_report(result)
    if args.output:
        if args.output.resolve() in {
            (ROOT / "results/llm_review_f_metrics.json").resolve(),
            (ROOT / "results/llm_review_annotations.csv").resolve(),
        } and args.output.exists():
            parser.exit(1, f"Error: refusing to overwrite preserved result {args.output}\n")
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
