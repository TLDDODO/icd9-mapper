#!/usr/bin/env python3
"""Run Step 2 LLM pipeline ONCE on the exact 95 deduplicated admission texts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from admissions import QueryEmbeddingCache, build_code_index, load_dictionary
from embedder import MiniLMEmbedder
from llm_layer import (
    CANDIDATE_POOL_SIZE,
    DEEPSEEK_PRICING_USD_PER_1M,
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    LLMConfig,
    NO_SUITABLE_CODE,
    OpenAICompatibleClient,
    estimate_cost_usd,
    run_llm_pipeline_for_text,
)

SGT = timezone(timedelta(hours=8))
DEFAULT_ANNOTATIONS = ROOT / "results/llm_review_annotations.csv"
DEFAULT_OUTPUT = ROOT / "results/llm_admissions_95_run.json"
DEFAULT_SUMMARY = ROOT / "results/llm_admissions_95_summary.json"


def load_95_admissions(csv_path: Path) -> list[dict]:
    items = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append({
                "item_id": row["item_id"],
                "raw_diagnosis": row["raw_diagnosis"],
                "admission_count": int(row["admission_count"]),
            })
    if len(items) != 95:
        raise ValueError(f"Expected 95 deduplicated admission items in {csv_path}, found {len(items)}")
    return items


def fetch_deepseek_balance(base_url: str, api_key_env: str) -> dict | None:
    if "deepseek.com" not in (base_url or "").lower():
        return None
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        return None
    req = urllib.request.Request(
        "https://api.deepseek.com/user/balance",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Run Step 2 LLM layer on the 95 admission texts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    args = parser.parse_args()

    items = load_95_admissions(args.input)
    print(f"[Run] Loaded {len(items)} deduplicated admission texts from {args.input}")

    balance_before = fetch_deepseek_balance(args.base_url, args.api_key_env)

    dictionary = load_dictionary(ROOT / "data/raw/D_ICD_DIAGNOSES.csv")
    titles = dict(zip(dictionary["icd9_code"], dictionary["long_title"]))
    embedder = MiniLMEmbedder()
    codes, embeddings = build_code_index(
        embedder, dictionary, "minilm", "all-MiniLM-L6-v2", cache_dir=ROOT / "data/cache"
    )
    query_cache = QueryEmbeddingCache(embedder)

    client = OpenAICompatibleClient(
        LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            temperature=0.0,
        )
    )

    started_at = datetime.now(SGT).isoformat(timespec="seconds")
    records = []
    for idx, item in enumerate(items, 1):
        res = run_llm_pipeline_for_text(
            raw_text=item["raw_diagnosis"],
            embedder=query_cache,
            codes=codes,
            embeddings=embeddings,
            titles=titles,
            llm_client=client,
            k=CANDIDATE_POOL_SIZE,
        )
        record = {
            "item_id": item["item_id"],
            "admission_count": item["admission_count"],
            **res,
        }
        records.append(record)
        if idx % 10 == 0 or idx == len(items):
            print(
                f"[Run] {idx}/{len(items)} | last={item['item_id']} "
                f"routing={res['routing']} verified={res['verification']['verified']} "
                f"sel={len(res['selected'])} latency={res['latency_ms']['total']:.0f}ms"
            )

    finished_at = datetime.now(SGT).isoformat(timespec="seconds")
    balance_after = fetch_deepseek_balance(args.base_url, args.api_key_env)

    total_prompt = sum(r["usage"]["prompt_tokens"] for r in records)
    total_completion = sum(r["usage"]["completion_tokens"] for r in records)
    total_tokens = sum(r["usage"]["total_tokens"] for r in records)
    total_cache_hit = sum(r["usage"]["prompt_cache_hit_tokens"] for r in records)
    total_cache_miss = sum(r["usage"]["prompt_cache_miss_tokens"] for r in records)
    total_cost_usd = round(
        estimate_cost_usd(total_prompt, total_completion, total_cache_hit), 6
    )

    latencies = [r["latency_ms"]["total"] for r in records]
    high_conf = sum(1 for r in records if r["routing"] == "high confidence")
    needs_review = sum(1 for r in records if r["routing"] == "needs review")
    verified_pass = sum(1 for r in records if r["verification"]["verified"])
    verified_fail = len(records) - verified_pass
    no_suitable = sum(1 for r in records if r["status"] == NO_SUITABLE_CODE or not r["selected"])

    summary = {
        "started_at": started_at,
        "finished_at": finished_at,
        "model_requested": args.model,
        "models_reported": sorted({r.get("llm_model") for r in records if r.get("llm_model")}),
        "base_url": args.base_url,
        "temperature": 0.0,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "items_processed": len(records),
        "routing_counts": {
            "high_confidence": high_conf,
            "needs_review": needs_review,
        },
        "verification_counts": {
            "passed": verified_pass,
            "failed": verified_fail,
        },
        "no_suitable_code_count": no_suitable,
        "tokens": {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "prompt_cache_hit_tokens": total_cache_hit,
            "prompt_cache_miss_tokens": total_cache_miss,
        },
        "pricing_usd_per_1m": DEEPSEEK_PRICING_USD_PER_1M,
        "estimated_cost_usd": total_cost_usd,
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            "total": round(sum(latencies), 2),
        },
        "balance_before": balance_before,
        "balance_after": balance_after,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"[Run] Saved full run to {args.output}")
    print(f"[Run] Saved summary to {args.summary}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
