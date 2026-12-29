#!/usr/bin/env python3
"""Re-score the saved 95-item runs with the sequencing rules. Offline, no LLM calls.

A first code counts as correct only if the LLM reviewer accepted it AND it is allowed in
first position. Reads the saved runs without changing them; writes
results/coding_rules_95.json.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coding_rules import check_sequencing
from llm_layer import route_llm_prediction

RESULTS = ROOT / "results"
THRESHOLD = 0.92


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def codes_of(row):
    return {c for c in row["selected_codes"].split(";") if c}


def summarise(rows):
    """rows: dicts with accepted, issues, high_before, high_after."""
    def hits(subset, strict):
        return sum(r["accepted"] and not (strict and r["issues"]) for r in subset)

    before = [r for r in rows if r["high_before"]]
    after = [r for r in rows if r["high_after"]]
    return {
        "n": len(rows),
        "accepted_by_llm_reviewer": hits(rows, False),
        "accepted_and_allowed_first": hits(rows, True),
        "high_confidence_before_rules": {"n": len(before), "correct": hits(before, True)},
        "high_confidence_after_rules": {"n": len(after), "correct": hits(after, True)},
        "flagged": [
            {"raw_text": r["text"], "codes": r["codes"],
             "accepted_by_llm_reviewer": r["accepted"],
             "rules": [i["rule"] for i in r["issues"]]}
            for r in rows if r["issues"]
        ],
    }


def llm_rows(titles):
    run = {r["item_id"]: r for r in load_json("llm_admissions_95_run.json")}
    notes = {r["blind_id"]: r for r in load_csv(RESULTS / "llm_blind_review_annotations.csv")}
    rows = []
    for entry in load_json("llm_blind_review_key.json")["entries"]:
        rec = run[entry["item_id"]]
        codes = [s["icd9_code"] for s in rec["selected"]]
        issues = check_sequencing(codes, titles)
        top1 = rec["vector_top1"]["icd9_code"] if rec["vector_top1"] else None
        rows.append({
            "text": rec["raw_text"], "codes": codes, "issues": issues,
            "accepted": bool(codes) and codes[0] in codes_of(notes[entry["blind_id"]]),
            "high_before": rec["routing"] == "high confidence",
            "high_after": route_llm_prediction(
                rec["verification"]["verified"], rec["selected"], top1, issues
            ) == "high confidence",
        })
    return rows


def embedding_rows(titles):
    preds = {}
    for p in load_json("minilm_admissions_after_ab_predictions.json"):
        preds.setdefault(p["diagnosis"], p["predictions"])
    rows = []
    for note in load_csv(RESULTS / "llm_review_annotations.csv"):
        top = preds[note["raw_diagnosis"]][0]
        issues = check_sequencing([top["icd9_code"]], titles)
        high = top["score"] >= THRESHOLD
        rows.append({
            "text": note["raw_diagnosis"], "codes": [top["icd9_code"]], "issues": issues,
            "accepted": top["icd9_code"] in codes_of(note),
            "high_before": high, "high_after": high and not issues,
        })
    return rows


def compute():
    titles = {
        r["icd9_code"].strip().upper(): r["long_title"]
        for r in load_csv(ROOT / "data/raw/D_ICD_DIAGNOSES.csv")
    }
    return {
        "embeddings_only": summarise(embedding_rows(titles)),
        "with_llm": summarise(llm_rows(titles)),
    }


if __name__ == "__main__":
    out = compute()
    path = RESULTS / "coding_rules_95.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
