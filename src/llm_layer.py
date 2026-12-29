"""Step 2 LLM layer: rewrite + 20-candidate retrieval, constrained select, verify, and routing."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from admissions import (
    QueryEmbeddingCache,
    merge_code_candidates,
    mentions_history,
    normalize_code,
    preprocess_diagnosis,
)
from coding_rules import check_sequencing
from non_diagnosis_terms import NO_DIAGNOSIS
from preprocess import icd9_to_chapter
from retriever import batch_retrieve

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_API_KEY_ENV = "DEEPSEEK_API_KEY"
CANDIDATE_POOL_SIZE = 20
MAX_SELECTED_CODES = 5
NO_SUITABLE_CODE = "no suitable code"

# Default USD per 1M tokens for DeepSeek deepseek-chat (audit against exact token counts).
DEEPSEEK_PRICING_USD_PER_1M = {
    "cache_hit_input": 0.028,
    "cache_miss_input": 0.28,
    "output": 0.42,
}

REWRITE_SYSTEM_PROMPT = """You are a clinical terminology normalizer for ICD-9-CM admission diagnosis coding.
Given a raw hospital admission diagnosis string:
1. Split it into individual clinical diagnoses, symptoms, or clinical reasons for admission.
2. Exclude pure hospital workflow, bed/room, transfer, or administrative terms that are not clinical diagnoses.
3. Rewrite each clinical item into concise, standard ICD-9-CM clinical terminology by expanding standard medical abbreviations.
4. Do NOT add anatomical site, etiology, acuity (acute/chronic), severity, or complications that are not explicitly stated in the raw text.
5. If the raw text contains no clinical diagnosis or symptom, return an empty list.

Return ONLY a valid JSON object with the exact schema:
{"diagnoses": ["standard clinical term 1", "standard clinical term 2"]}"""

SELECT_SYSTEM_PROMPT = """You are a clinical ICD-9-CM coder performing constrained code selection.
You will receive a raw admission diagnosis string and a numbered list of up to 20 candidate ICD-9-CM codes (code | long_title).

Follow these rules strictly:
1. You may ONLY select codes that appear in the provided 20 candidates. Never invent or modify a code.
2. Select one primary code per distinct clinical diagnosis in the raw text, up to 5 codes total, ordered with the most central admission diagnosis first.
3. Do NOT add anatomical site, etiology, acuity (acute/chronic), or complications not stated in the raw text. Prefer "unspecified" codes when detail is absent.
4. If none of the provided candidates accurately represent the raw text, return {"status": "no suitable code", "selected": []}.
5. For every selected code, provide:
   - "code": exact ICD-9-CM code string from the candidate list
   - "rationale": one concise sentence explaining why this code fits
   - "quote": an exact verbatim substring copied character-for-character from the raw admission text (preserving exact spelling, case, and punctuation).

Return ONLY a valid JSON object with the exact schema:
{
  "status": "ok" | "no suitable code",
  "selected": [
    {"code": "...", "rationale": "...", "quote": "..."}
  ]
}"""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = DEFAULT_API_KEY_ENV
    temperature: float = 0.0
    timeout: float = 60.0
    max_retries: int = 3


def normalize_chat_completions_url(base_url: str) -> str:
    url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _is_local_url(url: str) -> bool:
    lower = url.lower()
    return (
        lower.startswith("http://localhost")
        or lower.startswith("http://127.0.0.1")
        or lower.startswith("https://localhost")
        or lower.startswith("https://127.0.0.1")
    )


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit_tokens: int = 0,
    pricing: dict[str, float] | None = None,
) -> float:
    rates = pricing or DEEPSEEK_PRICING_USD_PER_1M
    hit = max(0, min(cache_hit_tokens, prompt_tokens))
    miss = max(0, prompt_tokens - hit)
    return (
        (hit * rates["cache_hit_input"]
         + miss * rates["cache_miss_input"]
         + max(0, completion_tokens) * rates["output"])
        / 1_000_000.0
    )


class OpenAICompatibleClient:
    """Minimal stdlib OpenAI-compatible chat completions client (DeepSeek, Ollama, etc.)."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        transport: Callable[[urllib.request.Request, float], dict[str, Any]] | None = None,
    ):
        self.config = config or LLMConfig()
        self.endpoint = normalize_chat_completions_url(self.config.base_url)
        self._transport = transport

    def _get_api_key(self) -> str:
        env_name = self.config.api_key_env
        key = os.environ.get(env_name, "").strip() if env_name else ""
        if not key and not _is_local_url(self.endpoint):
            raise RuntimeError(
                f"Missing API key in environment variable {env_name!r} for {self.endpoint}."
            )
        return key

    def _default_transport(self, req: urllib.request.Request, timeout: float) -> dict[str, Any]:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def chat(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
    ) -> dict[str, Any]:
        api_key = self._get_api_key()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body = json.dumps(payload).encode("utf-8")
        transport = self._transport or self._default_transport

        last_exc: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            req = urllib.request.Request(
                self.endpoint, data=body, headers=headers, method="POST"
            )
            t0 = time.perf_counter()
            try:
                data = transport(req, self.config.timeout)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                choices = data.get("choices") or []
                content = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content") or ""
                usage_raw = data.get("usage") or {}
                prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
                completion_tokens = int(usage_raw.get("completion_tokens") or 0)
                total_tokens = int(
                    usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens)
                )
                # DeepSeek reports prompt_cache_hit_tokens / prompt_cache_miss_tokens,
                # OpenAI reports prompt_tokens_details.cached_tokens.
                details = usage_raw.get("prompt_tokens_details") or {}
                cache_hit = int(
                    usage_raw.get("prompt_cache_hit_tokens")
                    or details.get("cached_tokens")
                    or 0
                )
                cache_miss = int(
                    usage_raw.get("prompt_cache_miss_tokens")
                    if usage_raw.get("prompt_cache_miss_tokens") is not None
                    else max(0, prompt_tokens - cache_hit)
                )
                return {
                    "content": content,
                    "model": data.get("model", self.config.model),
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                        "prompt_cache_hit_tokens": cache_hit,
                        "prompt_cache_miss_tokens": cache_miss,
                    },
                    "latency_ms": latency_ms,
                }
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.config.max_retries:
                    time.sleep(min(8.0, 1.5 * (2 ** attempt)))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(8.0, 1.5 * (2 ** attempt)))
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object, tolerating optional markdown code fences."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty LLM response"
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # Try extracting the outermost JSON object if surrounded by prose.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None, f"invalid JSON: {exc}"
        else:
            return None, f"invalid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "JSON root must be an object"
    return parsed, None


def rewrite_admission_text(raw_text: str, llm_client: Any) -> dict[str, Any]:
    """Step 2.1a: Split and normalize raw admission text into standard ICD-9-CM terms."""
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Raw admission diagnosis text:\n{raw_text}"},
    ]
    resp = llm_client.chat(messages, json_mode=True)
    parsed, err = parse_json_object(resp["content"])
    diagnoses: list[str] = []
    if parsed is not None and isinstance(parsed.get("diagnoses"), list):
        for item in parsed["diagnoses"]:
            if isinstance(item, str) and item.strip():
                term = re.sub(r"\s+", " ", item.strip())
                if term not in diagnoses:
                    diagnoses.append(term)
    elif err is None:
        err = "missing 'diagnoses' list in rewrite response"
    return {
        "rewritten_terms": diagnoses,
        "parse_error": err,
        "raw_response": resp["content"],
        "usage": resp["usage"],
        "latency_ms": resp["latency_ms"],
        "model": resp.get("model"),
    }


def _interleave_unique(orig_queries: list[str], rewritten_queries: list[str]) -> list[str]:
    """Interleave original and rewritten queries while preserving order and deduplicating."""
    combined: list[str] = []
    seen: set[str] = set()
    max_len = max(len(orig_queries), len(rewritten_queries))
    for i in range(max_len):
        for source in (orig_queries, rewritten_queries):
            if i < len(source):
                q = source[i]
                if q and q not in seen:
                    seen.add(q)
                    combined.append(q)
    return combined


def _retrieve_for_queries(
    raw_text: str,
    queries: list[str],
    embedder: Any,
    codes: list[str],
    embeddings: Any,
    titles: dict[str, str],
    k: int,
) -> list[dict[str, Any]]:
    """Retrieve and merge candidates for a single admission using existing MiniLM index."""
    if not queries:
        return []
    unique_queries = list(dict.fromkeys(queries))
    total = len(codes)
    depth = min(total, max(k, 50))
    demote = not mentions_history(raw_text)

    while True:
        results = batch_retrieve(unique_queries, embedder, codes, embeddings, k=depth)
        retrieved = dict(zip(unique_queries, results))
        per_query = [(q, retrieved[q]) for q in unique_queries]
        merged = merge_code_candidates(raw_text, per_query, titles, k=k)
        if depth >= total:
            return merged
        complete = True
        for _, items in per_query:
            available = sum(
                1 for item in items
                if not (demote and item["chapter"].upper().startswith("V")
                        and re.search(r"personal history|family history", titles.get(item["chapter"], ""), re.IGNORECASE))
            )
            if available < k:
                complete = False
                break
        if complete:
            return merged
        depth = min(total, depth * 2)


def build_candidate_pool(
    raw_text: str,
    rewritten_terms: list[str],
    embedder: Any,
    codes: list[str],
    embeddings: Any,
    titles: dict[str, str],
    k: int = CANDIDATE_POOL_SIZE,
) -> dict[str, Any]:
    """Retrieve pure vector top-1 (original queries) and merged k-candidate pool (original + rewritten)."""
    orig_queries = preprocess_diagnosis(raw_text)
    rewritten_queries: list[str] = []
    for term in rewritten_terms:
        for q in preprocess_diagnosis(term):
            if q not in rewritten_queries:
                rewritten_queries.append(q)

    # Pure vector retrieval #1 candidate on original preprocessed queries only.
    vector_candidates = _retrieve_for_queries(
        raw_text, orig_queries, embedder, codes, embeddings, titles, k=5
    )
    vector_top1 = None
    if vector_candidates:
        top = vector_candidates[0]
        vector_top1 = {
            "icd9_code": top["label"],
            "title": titles[top["label"]],
            "score": float(top["score"]),
            "matched_query": top["matched_query"],
        }

    combined_queries = _interleave_unique(orig_queries, rewritten_queries)
    merged_raw = _retrieve_for_queries(
        raw_text, combined_queries, embedder, codes, embeddings, titles, k=k
    )
    candidates = [
        {
            "rank": idx,
            "icd9_code": c["label"],
            "title": titles[c["label"]],
            "chapter": icd9_to_chapter(c["label"]),
            "score": float(c["score"]),
            "matched_query": c["matched_query"],
        }
        for idx, c in enumerate(merged_raw, 1)
    ]
    return {
        "orig_queries": orig_queries,
        "rewritten_queries": rewritten_queries,
        "combined_queries": combined_queries,
        "vector_top1": vector_top1,
        "candidates": candidates,
    }


def select_codes(
    raw_text: str,
    candidates: list[dict[str, Any]],
    llm_client: Any,
) -> dict[str, Any]:
    """Step 2.2: Constrained selection from the 20 candidates."""
    candidate_lines = [
        f"{i}. {c['icd9_code']} | {c['title']}"
        for i, c in enumerate(candidates, 1)
    ]
    user_msg = (
        f"Raw admission diagnosis text:\n{raw_text}\n\n"
        f"Candidate ICD-9-CM codes ({len(candidates)} total):\n"
        + "\n".join(candidate_lines)
    )
    messages = [
        {"role": "system", "content": SELECT_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    resp = llm_client.chat(messages, json_mode=True)
    parsed, err = parse_json_object(resp["content"])
    status = NO_SUITABLE_CODE
    selected: list[dict[str, str]] = []
    if parsed is not None:
        raw_status = str(parsed.get("status", "")).strip().lower()
        raw_selected = parsed.get("selected")
        if raw_status == NO_SUITABLE_CODE:
            status = NO_SUITABLE_CODE
            selected = []
        elif isinstance(raw_selected, list):
            status = "ok" if raw_selected else NO_SUITABLE_CODE
            for item in raw_selected:
                if not isinstance(item, dict):
                    err = "selection entry is not an object"
                    continue
                selected.append({
                    "code": str(item.get("code", "")).strip(),
                    "rationale": str(item.get("rationale", "")).strip(),
                    "quote": str(item.get("quote", "")),
                })
        else:
            err = "missing 'selected' list in selection response"
    return {
        "status": status,
        "selected": selected,
        "parse_error": err,
        "raw_response": resp["content"],
        "usage": resp["usage"],
        "latency_ms": resp["latency_ms"],
        "model": resp.get("model"),
    }


def verify_selection(
    raw_text: str,
    candidates: list[dict[str, Any]],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Step 2.3: Automated verification of candidate membership and verbatim quotes."""
    reasons: list[str] = []
    if selection.get("parse_error"):
        reasons.append(f"parse_error: {selection['parse_error']}")

    status = selection.get("status")
    selected = selection.get("selected") or []
    if status == NO_SUITABLE_CODE or not selected:
        reasons.append(NO_SUITABLE_CODE)
        return {"verified": False, "reasons": reasons}

    if len(selected) > MAX_SELECTED_CODES:
        reasons.append(f"selected {len(selected)} codes exceeds max {MAX_SELECTED_CODES}")

    candidate_codes = {normalize_code(c["icd9_code"]) for c in candidates}
    seen_codes: set[str] = set()
    for idx, item in enumerate(selected, 1):
        code = normalize_code(item.get("code", ""))
        quote = item.get("quote", "")
        rationale = item.get("rationale", "").strip()
        if not code or code not in candidate_codes:
            reasons.append(f"item {idx}: code {code!r} not in 20 candidates")
        if code in seen_codes:
            reasons.append(f"item {idx}: duplicate code {code!r}")
        seen_codes.add(code)
        if not isinstance(quote, str) or not quote:
            reasons.append(f"item {idx}: empty quote")
        elif quote not in raw_text:
            reasons.append(f"item {idx}: quote {quote!r} not verbatim in raw text")
        if not rationale:
            reasons.append(f"item {idx}: empty rationale")

    return {"verified": len(reasons) == 0, "reasons": reasons}


def route_llm_prediction(
    verified: bool,
    selected: list[dict[str, Any]],
    vector_top1_code: str | None,
    coding_issues: list[dict[str, str]] | None = None,
) -> str:
    """Step 2.4: 'high confidence' iff verified, no sequencing issue, and LLM #1 == vector #1."""
    if not verified or not selected or not vector_top1_code or coding_issues:
        return "needs review"
    llm_top1 = normalize_code(selected[0].get("code") or selected[0].get("icd9_code", ""))
    if llm_top1 == normalize_code(vector_top1_code):
        return "high confidence"
    return "needs review"


def _sum_usage(usages: list[dict[str, int]]) -> dict[str, int]:
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    return {k: sum(int(u.get(k, 0)) for u in usages) for k in keys}


def run_llm_pipeline_for_text(
    raw_text: str,
    embedder: Any,
    codes: list[str],
    embeddings: Any,
    titles: dict[str, str],
    llm_client: Any,
    k: int = CANDIDATE_POOL_SIZE,
) -> dict[str, Any]:
    """Run full Step 2 pipeline (rewrite -> 20-candidate retrieval -> select -> verify -> route)."""
    cache_embedder = embedder if isinstance(embedder, QueryEmbeddingCache) else QueryEmbeddingCache(embedder)

    rewrite_res = rewrite_admission_text(raw_text, llm_client)
    pool = build_candidate_pool(
        raw_text=raw_text,
        rewritten_terms=rewrite_res["rewritten_terms"],
        embedder=cache_embedder,
        codes=codes,
        embeddings=embeddings,
        titles=titles,
        k=k,
    )

    # Graceful handling when neither original nor rewritten queries yield any diagnosis.
    if not pool["combined_queries"] or not pool["candidates"]:
        usage = _sum_usage([rewrite_res["usage"]])
        return {
            "raw_text": raw_text,
            "status": NO_DIAGNOSIS,
            "llm_enabled": True,
            "orig_queries": pool["orig_queries"],
            "rewritten_terms": rewrite_res["rewritten_terms"],
            "rewritten_queries": pool["rewritten_queries"],
            "combined_queries": pool["combined_queries"],
            "vector_top1": pool["vector_top1"],
            "candidates": [],
            "selected": [],
            "verification": {"verified": False, "reasons": [NO_DIAGNOSIS]},
            "coding_issues": [],
            "routing": "needs review",
            "usage": usage,
            "estimated_cost_usd": round(
                estimate_cost_usd(
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                    usage["prompt_cache_hit_tokens"],
                ),
                6,
            ),
            "latency_ms": {
                "rewrite": rewrite_res["latency_ms"],
                "select": 0.0,
                "total": rewrite_res["latency_ms"],
            },
            "rewrite_parse_error": rewrite_res["parse_error"],
            "select_parse_error": None,
            "llm_model": rewrite_res.get("model"),
        }

    select_res = select_codes(raw_text, pool["candidates"], llm_client)
    verification = verify_selection(raw_text, pool["candidates"], select_res)

    candidate_by_code = {normalize_code(c["icd9_code"]): c for c in pool["candidates"]}
    enriched_selected = []
    for rank, item in enumerate(select_res["selected"], 1):
        norm = normalize_code(item["code"])
        cand = candidate_by_code.get(norm)
        enriched_selected.append({
            "rank": rank,
            "icd9_code": cand["icd9_code"] if cand else norm,
            "title": cand["title"] if cand else titles.get(norm, ""),
            "chapter": cand["chapter"] if cand else icd9_to_chapter(norm),
            "rationale": item["rationale"],
            "quote": item["quote"],
        })

    vector_top1_code = pool["vector_top1"]["icd9_code"] if pool["vector_top1"] else None
    coding_issues = check_sequencing([s["icd9_code"] for s in enriched_selected], titles)
    routing = route_llm_prediction(
        verification["verified"], enriched_selected, vector_top1_code, coding_issues
    )
    usage = _sum_usage([rewrite_res["usage"], select_res["usage"]])
    total_latency = round(rewrite_res["latency_ms"] + select_res["latency_ms"], 2)

    return {
        "raw_text": raw_text,
        "status": select_res["status"],
        "llm_enabled": True,
        "orig_queries": pool["orig_queries"],
        "rewritten_terms": rewrite_res["rewritten_terms"],
        "rewritten_queries": pool["rewritten_queries"],
        "combined_queries": pool["combined_queries"],
        "vector_top1": pool["vector_top1"],
        "candidates": pool["candidates"],
        "selected": enriched_selected,
        "verification": verification,
        "coding_issues": coding_issues,
        "routing": routing,
        "usage": usage,
        "estimated_cost_usd": round(
            estimate_cost_usd(
                usage["prompt_tokens"],
                usage["completion_tokens"],
                usage["prompt_cache_hit_tokens"],
            ),
            6,
        ),
        "latency_ms": {
            "rewrite": rewrite_res["latency_ms"],
            "select": select_res["latency_ms"],
            "total": total_latency,
        },
        "rewrite_parse_error": rewrite_res["parse_error"],
        "select_parse_error": select_res["parse_error"],
        "llm_model": select_res.get("model") or rewrite_res.get("model"),
    }
