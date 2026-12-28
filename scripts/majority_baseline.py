"""Fixed baseline: always guess the five most frequent diagnosis codes."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from admissions import icd9_prefix, load_admissions, load_dictionary


CATEGORY_TITLES = {
    "427": "Cardiac dysrhythmias",
    "276": "Disorders of fluid, electrolyte, and acid-base balance",
    "401": "Essential hypertension",
    "584": "Acute kidney failure",
    "250": "Diabetes mellitus",
    "038": "Septicemia",
    "410": "Acute myocardial infarction",
    "428": "Heart failure",
    "518": "Other diseases of lung",
}


def compute(records, titles):
    variants = {}
    for name, transform in [
        ("prefix", icd9_prefix),
        ("exact", lambda c: c),
    ]:
        admissions = Counter()
        primary = Counter()
        for r in records:
            admissions.update(set(transform(c) for c in r["all_codes"]))
            primary[transform(r["primary_code"])] += 1

        for counting, counter in [
            ("admissions", admissions),
            ("primary", primary),
        ]:
            top = sorted(counter.items(), key=lambda x: (-x[1], x[0]))[:5]
            guesses = {c for c, _ in top}
            any_hits = sum(bool(guesses & {transform(c) for c in r["all_codes"]}) for r in records)
            primary_hits = sum(transform(r["primary_code"]) in guesses for r in records)
            variants[f"{name}_by_{counting}_frequency"] = {
                "top_codes": [
                    {"code": c, "frequency": n, "title": titles.get(c) or CATEGORY_TITLES.get(c)}
                    for c, n in top
                ],
                "any_code_hits": any_hits,
                "primary_code_hits": primary_hits,
            }
    return {
        "n_samples": len(records),
        "note": (
            "Frequencies are computed on the same 129 admissions. "
            "The reported 118/129 any-code hits use the five most frequent categories across all admission codes; "
            "the reported 52/129 primary-code hits use the five most frequent primary-diagnosis categories. "
            "These are two different fixed sets."
        ),
        "variants": variants,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "results" / "majority_baseline.json"))
    args = parser.parse_args()
    records, _ = load_admissions(ROOT / "data/raw/ADMISSIONS.csv", ROOT / "data/raw/DIAGNOSES_ICD.csv")
    d = load_dictionary(ROOT / "data/raw/D_ICD_DIAGNOSES.csv")
    result = compute(records, dict(zip(d["icd9_code"], d["long_title"])))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
