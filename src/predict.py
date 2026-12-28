"""Single-diagnosis prediction using the ICD-9 code index."""

import contextlib
import json
import math
import sys
from pathlib import Path

from admissions import (
    QueryEmbeddingCache, build_code_index, load_dictionary,
    preprocess_diagnosis, retrieve_codes,
)
from non_diagnosis_terms import NO_DIAGNOSIS
from icd10_crosswalk import ICD10Crosswalk, format_crosswalk
from preprocess import icd9_to_chapter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = 0.92


def predict(text: str, model="minilm", threshold=DEFAULT_THRESHOLD):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Diagnosis text must not be empty.")
    queries = preprocess_diagnosis(text)
    if threshold is None:
        threshold = DEFAULT_THRESHOLD
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be a finite number.")
    if not queries:
        return {
            "input": text,
            "model": model,
            "status": NO_DIAGNOSIS,
            "sub_diagnoses": [],
            "candidates": [],
            "routing": NO_DIAGNOSIS,
        }

    crosswalk = ICD10Crosswalk()
    with contextlib.redirect_stdout(sys.stderr):
        from embedder import ClinicalBERTEmbedder, MiniLMEmbedder
        if model == "minilm":
            embedder, model_name = MiniLMEmbedder(), "all-MiniLM-L6-v2"
        elif model == "clinicalbert":
            embedder, model_name = ClinicalBERTEmbedder(), ClinicalBERTEmbedder.MODEL_NAME
        else:
            raise ValueError(f"Unsupported model: {model}")
        dictionary = load_dictionary(ROOT / "data/raw/D_ICD_DIAGNOSES.csv")
        titles = dict(zip(dictionary["icd9_code"], dictionary["long_title"]))
        codes, embeddings = build_code_index(
            embedder, dictionary, model, model_name, cache_dir=ROOT / "data/cache"
        )
        result = retrieve_codes(
            [{"diagnosis": text, "queries": queries}],
            QueryEmbeddingCache(embedder), codes, embeddings, titles, k=5,
        )[0]

    candidates = []
    for rank, p in enumerate(result, 1):
        candidates.append({
            "rank": rank,
            "icd9_code": p["label"],
            "title": titles[p["label"]],
            "chapter": icd9_to_chapter(p["label"]),
            "score": p["score"],
            "icd10": crosswalk.lookup(p["label"]),
        })
    routing = "high confidence" if candidates and candidates[0]["score"] >= threshold else "needs review"
    return {
        "input": text,
        "model": model,
        "status": "ok",
        "sub_diagnoses": queries,
        "candidates": candidates,
        "routing": routing,
    }


def print_prediction(result, as_json=False):
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if result.get("status") == NO_DIAGNOSIS:
        print(NO_DIAGNOSIS)
        return
    print(f'Input: {result["input"]}')
    print(f'Model: {result["model"]} (code index)')
    print("Preprocessed sub-diagnoses: " + json.dumps(result["sub_diagnoses"], ensure_ascii=False))
    for c in result["candidates"]:
        print(f'{c["rank"]}. {c["icd9_code"]} | {c["title"]} | {c["chapter"]} | score={c["score"]:.4f}')
        for line in format_crosswalk(c["icd10"]):
            print("   " + line)
    print("ICD-10-CM codes and names come from the official CMS 2018 GEMs crosswalk, not direct model predictions.")
    print(f'routing: {result["routing"]}')
    print("Human confirmation is required for both high confidence and needs review predictions.")
