"""Single-diagnosis prediction using the ICD-9 code index (with optional Step 2 LLM layer)."""

import contextlib
import json
import math
import sys
from pathlib import Path

from admissions import (
    QueryEmbeddingCache, build_code_index, load_dictionary,
    preprocess_diagnosis, retrieve_codes,
)
from coding_rules import check_sequencing
from non_diagnosis_terms import NO_DIAGNOSIS
from icd10_crosswalk import ICD10Crosswalk, format_crosswalk
from preprocess import icd9_to_chapter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = 0.92


def predict(
    text: str,
    model="minilm",
    threshold=DEFAULT_THRESHOLD,
    use_llm: bool = False,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key_env: str | None = None,
    llm_client=None,
):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Diagnosis text must not be empty.")
    if threshold is None:
        threshold = DEFAULT_THRESHOLD
    if not math.isfinite(threshold):
        raise ValueError("Threshold must be a finite number.")

    queries = preprocess_diagnosis(text)
    if not use_llm and not queries:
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
        if use_llm:
            from llm_layer import (
                DEFAULT_API_KEY_ENV,
                DEFAULT_BASE_URL,
                DEFAULT_MODEL,
                LLMConfig,
                OpenAICompatibleClient,
                run_llm_pipeline_for_text,
            )
            client = llm_client or OpenAICompatibleClient(
                LLMConfig(
                    base_url=llm_base_url or DEFAULT_BASE_URL,
                    model=llm_model or DEFAULT_MODEL,
                    api_key_env=llm_api_key_env or DEFAULT_API_KEY_ENV,
                )
            )
            llm_out = run_llm_pipeline_for_text(
                raw_text=text,
                embedder=QueryEmbeddingCache(embedder),
                codes=codes,
                embeddings=embeddings,
                titles=titles,
                llm_client=client,
            )
        else:
            result = retrieve_codes(
                [{"diagnosis": text, "queries": queries}],
                QueryEmbeddingCache(embedder), codes, embeddings, titles, k=5,
            )[0]

    if use_llm:
        selected = []
        for item in llm_out["selected"]:
            selected.append({
                **item,
                "icd10": crosswalk.lookup(item["icd9_code"]),
            })
        return {
            "input": text,
            "model": model,
            "llm_enabled": True,
            "llm_model": llm_out["llm_model"],
            "status": llm_out["status"],
            "sub_diagnoses": llm_out["orig_queries"],
            "rewritten_terms": llm_out["rewritten_terms"],
            "vector_top1": llm_out["vector_top1"],
            "candidates": llm_out["candidates"],
            "selected": selected,
            "verification": llm_out["verification"],
            "coding_issues": llm_out["coding_issues"],
            "routing": llm_out["routing"],
            "usage": llm_out["usage"],
            "estimated_cost_usd": llm_out["estimated_cost_usd"],
            "latency_ms": llm_out["latency_ms"],
        }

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
    # Candidates are alternatives, not a claim, so only the first one is checked.
    coding_issues = check_sequencing([c["icd9_code"] for c in candidates[:1]], titles)
    confident = bool(candidates) and candidates[0]["score"] >= threshold and not coding_issues
    routing = "high confidence" if confident else "needs review"
    return {
        "input": text,
        "model": model,
        "status": "ok",
        "sub_diagnoses": queries,
        "candidates": candidates,
        "coding_issues": coding_issues,
        "routing": routing,
    }


def _print_coding_issues(result):
    for issue in result.get("coding_issues", []):
        print(f'coding issue: {issue["message"]}')


def print_prediction(result, as_json=False):
    if as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if result.get("llm_enabled"):
        print(f'Input: {result["input"]}')
        print(f'Model: {result["model"]} (code index) + LLM ({result.get("llm_model")})')
        print("Rewritten diagnoses: " + json.dumps(result.get("rewritten_terms", []), ensure_ascii=False))
        selected = result.get("selected", [])
        if not selected:
            print(f'Selected: {result.get("status")}')
        else:
            for s in selected:
                print(f'{s["rank"]}. {s["icd9_code"]} | {s["title"]} | {s["chapter"]}')
                print(f'   quote: "{s["quote"]}"')
                print(f'   rationale: {s["rationale"]}')
                for line in format_crosswalk(s.get("icd10")):
                    print("   " + line)
        ver = result.get("verification", {})
        print(f'verified: {ver.get("verified")}')
        if ver.get("reasons"):
            print(f'verification_reasons: {ver["reasons"]}')
        print("ICD-10-CM codes and names come from the official CMS 2018 GEMs crosswalk, not direct model predictions.")
        _print_coding_issues(result)
        print(f'routing: {result["routing"]}')
        print("Human confirmation is required for both high confidence and needs review predictions.")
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
    _print_coding_issues(result)
    print(f'routing: {result["routing"]}')
    print("Human confirmation is required for both high confidence and needs review predictions.")
