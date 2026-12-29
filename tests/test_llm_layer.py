"""Offline mocked unit tests for Step 2 LLM layer and blind review generator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_blind_review
import llm_layer
import predict


class FakeEmbedder:
    """Deterministic unit-vector embedder keyed by keyword overlap."""

    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, texts, batch_size=64):
        vecs = []
        for text in texts:
            low = text.lower()
            v = np.array([1.0 if kw in low else 0.0 for kw in self.vocab], dtype=np.float32)
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            else:
                v = np.ones(len(self.vocab), dtype=np.float32) / np.sqrt(len(self.vocab))
            vecs.append(v)
        return np.vstack(vecs)


class SequencedFakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, json_mode=True):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        content = self.responses.pop(0)
        return {
            "content": content,
            "model": "deepseek-chat",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_cache_hit_tokens": 50,
                "prompt_cache_miss_tokens": 50,
            },
            "latency_ms": 12.5,
        }


def _mini_index():
    entries = [
        ("99591", "Sepsis"),
        ("99592", "Severe sepsis"),
        ("78552", "Septic shock"),
        ("V1259", "Personal history of other diseases of circulatory system"),
        ("486", "Pneumonia, organism unspecified"),
        ("4829", "Bacterial pneumonia, unspecified"),
        ("4280", "Congestive heart failure, unspecified"),
        ("4019", "Unspecified essential hypertension"),
        ("5849", "Acute kidney failure, unspecified"),
        ("25000", "Diabetes mellitus without mention of complication"),
    ]
    # Add filler codes so pool can hold 20 candidates.
    for i in range(15):
        entries.append((f"799{i:02d}", f"Other ill-defined condition {i}"))
    vocab = ["sepsis", "shock", "history", "pneumonia", "bacterial", "heart", "hypertension", "kidney", "diabetes", "other"]
    embedder = FakeEmbedder(vocab)
    codes = [c for c, _ in entries]
    titles = dict(entries)
    embeddings = embedder.encode([t for _, t in entries])
    return embedder, codes, embeddings, titles


def test_url_normalization_and_api_key_env(monkeypatch):
    assert llm_layer.normalize_chat_completions_url("https://api.deepseek.com") == "https://api.deepseek.com/v1/chat/completions"
    assert llm_layer.normalize_chat_completions_url("https://api.deepseek.com/v1") == "https://api.deepseek.com/v1/chat/completions"
    assert llm_layer.normalize_chat_completions_url("http://localhost:11434/v1/") == "http://localhost:11434/v1/chat/completions"

    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    remote = llm_layer.OpenAICompatibleClient(
        llm_layer.LLMConfig(base_url="https://api.deepseek.com/v1", api_key_env="TEST_MISSING_KEY")
    )
    with pytest.raises(RuntimeError, match="TEST_MISSING_KEY"):
        remote.chat([{"role": "user", "content": "hi"}])

    # Local Ollama endpoint works without an API key.
    seen = {}
    def fake_transport(req, timeout):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["auth"] = req.headers.get("Authorization")
        return {
            "model": "llama3",
            "choices": [{"message": {"content": '{"diagnoses": ["sepsis"]}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    local = llm_layer.OpenAICompatibleClient(
        llm_layer.LLMConfig(base_url="http://localhost:11434/v1", model="llama3", api_key_env="TEST_MISSING_KEY"),
        transport=fake_transport,
    )
    resp = local.chat([{"role": "user", "content": "hi"}])
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["body"]["temperature"] == 0.0
    assert seen["auth"] is None
    assert resp["usage"]["total_tokens"] == 15


def test_rewrite_and_20_candidate_merge_with_history_demotion():
    embedder, codes, embeddings, titles = _mini_index()
    pool = llm_layer.build_candidate_pool(
        raw_text="PNA; SEPSIS",
        rewritten_terms=["pneumonia", "sepsis"],
        embedder=embedder,
        codes=codes,
        embeddings=embeddings,
        titles=titles,
        k=20,
    )
    assert len(pool["candidates"]) == 20
    # Both pneumonia and sepsis codes appear in merged 20-candidate pool.
    cand_codes = [c["icd9_code"] for c in pool["candidates"]]
    assert "486" in cand_codes
    assert "99591" in cand_codes
    # History V-code is demoted past all 24 non-history codes when raw text does not mention history.
    assert "V1259" not in cand_codes
    assert pool["vector_top1"] is not None


def test_verify_rejects_code_outside_20_and_non_verbatim_quote():
    candidates = [
        {"icd9_code": "99591", "title": "Sepsis"},
        {"icd9_code": "486", "title": "Pneumonia, organism unspecified"},
    ]
    # Code outside candidates -> verified=False
    bad_code = {
        "status": "ok",
        "parse_error": None,
        "selected": [{"code": "99999", "rationale": "Made up.", "quote": "SEPSIS"}],
    }
    v1 = llm_layer.verify_selection("SEPSIS; PNA", candidates, bad_code)
    assert v1["verified"] is False
    assert any("not in 20 candidates" in r for r in v1["reasons"])

    # Quote not verbatim in raw text -> verified=False
    bad_quote = {
        "status": "ok",
        "parse_error": None,
        "selected": [{"code": "99591", "rationale": "Matches sepsis.", "quote": "sepsis"}],
    }
    v2 = llm_layer.verify_selection("SEPSIS; PNA", candidates, bad_quote)
    assert v2["verified"] is False
    assert any("not verbatim" in r for r in v2["reasons"])

    # Valid code + exact verbatim quote -> verified=True
    good = {
        "status": "ok",
        "parse_error": None,
        "selected": [{"code": "99591", "rationale": "Exact match.", "quote": "SEPSIS"}],
    }
    v3 = llm_layer.verify_selection("SEPSIS; PNA", candidates, good)
    assert v3["verified"] is True
    assert v3["reasons"] == []

    # No suitable code -> verified=False
    none_sel = {"status": "no suitable code", "parse_error": None, "selected": []}
    v4 = llm_layer.verify_selection("SEPSIS; PNA", candidates, none_sel)
    assert v4["verified"] is False


def test_routing_llm_enabled_vs_disabled():
    # LLM enabled: verified & LLM #1 == vector #1 -> high confidence
    assert llm_layer.route_llm_prediction(True, [{"icd9_code": "99591"}], "99591") == "high confidence"
    # Mismatch -> needs review
    assert llm_layer.route_llm_prediction(True, [{"icd9_code": "99592"}], "99591") == "needs review"
    # Unverified -> needs review even if codes match
    assert llm_layer.route_llm_prediction(False, [{"icd9_code": "99591"}], "99591") == "needs review"
    # Empty selection -> needs review
    assert llm_layer.route_llm_prediction(True, [], "99591") == "needs review"


def test_full_pipeline_high_confidence_and_mismatch_and_no_diagnosis():
    embedder, codes, embeddings, titles = _mini_index()

    # Case 1: verified + LLM #1 == vector #1 -> high confidence
    llm_match = SequencedFakeLLM([
        json.dumps({"diagnoses": ["pneumonia"]}),
        json.dumps({
            "status": "ok",
            "selected": [
                {"code": "486", "rationale": "Raw text states pneumonia.", "quote": "PNEUMONIA"}
            ],
        }),
    ])
    res1 = llm_layer.run_llm_pipeline_for_text(
        "PNEUMONIA", embedder, codes, embeddings, titles, llm_match
    )
    assert res1["rewritten_terms"] == ["pneumonia"]
    assert res1["verification"]["verified"] is True
    assert res1["vector_top1"]["icd9_code"] == "486"
    assert res1["routing"] == "high confidence"
    assert res1["usage"]["total_tokens"] == 280

    # Case 1b: same agreement, but sepsis is not allowed first -> needs review
    llm_sepsis = SequencedFakeLLM([
        json.dumps({"diagnoses": ["sepsis"]}),
        json.dumps({
            "status": "ok",
            "selected": [
                {"code": "99591", "rationale": "Raw text states sepsis.", "quote": "SEPSIS"}
            ],
        }),
    ])
    res1b = llm_layer.run_llm_pipeline_for_text(
        "SEPSIS", embedder, codes, embeddings, titles, llm_sepsis
    )
    assert res1b["verification"]["verified"] is True
    assert res1b["vector_top1"]["icd9_code"] == "99591"
    assert res1b["coding_issues"]
    assert res1b["routing"] == "needs review"

    # Case 2: verified + LLM #1 != vector #1 -> needs review
    llm_diff = SequencedFakeLLM([
        json.dumps({"diagnoses": ["severe sepsis"]}),
        json.dumps({
            "status": "ok",
            "selected": [
                {"code": "99592", "rationale": "Selected severe sepsis.", "quote": "SEPSIS"}
            ],
        }),
    ])
    res2 = llm_layer.run_llm_pipeline_for_text(
        "SEPSIS", embedder, codes, embeddings, titles, llm_diff
    )
    assert res2["verification"]["verified"] is True
    assert res2["routing"] == "needs review"

    # Case 3: non-diagnosis only -> graceful no diagnosis found + needs review
    llm_empty = SequencedFakeLLM([json.dumps({"diagnoses": []})])
    res3 = llm_layer.run_llm_pipeline_for_text(
        "TELEMETRY", embedder, codes, embeddings, titles, llm_empty
    )
    assert res3["status"] == "no diagnosis found"
    assert res3["verification"]["verified"] is False
    assert res3["routing"] == "needs review"


def test_blind_review_html_has_no_leaks(tmp_path):
    records = [
        {
            "item_id": "item_001",
            "admission_count": 3,
            "raw_text": "SEPSIS",
            "status": "ok",
            "routing": "high confidence",
            "verification": {"verified": True, "reasons": []},
            "selected": [
                {
                    "rank": 1,
                    "icd9_code": "99591",
                    "title": "Sepsis",
                    "rationale": "SECRET_RATIONALE_TEXT",
                    "quote": "SECRET_QUOTE_TEXT",
                },
                {
                    "rank": 2,
                    "icd9_code": "99592",
                    "title": "Severe sepsis",
                    "rationale": "ANOTHER_SECRET",
                    "quote": "SEPSIS",
                },
            ],
        },
        {
            "item_id": "item_002",
            "admission_count": 1,
            "raw_text": "TELEMETRY",
            "status": "no suitable code",
            "routing": "needs review",
            "verification": {"verified": False, "reasons": ["no suitable code"]},
            "selected": [],
        },
    ]
    run_path = tmp_path / "run.json"
    html_path = tmp_path / "blind.html"
    key_path = tmp_path / "key.json"
    run_path.write_text(json.dumps(records), encoding="utf-8")

    generate_blind_review.generate_files(run_path, html_path, key_path)
    html = html_path.read_text(encoding="utf-8")
    key = json.loads(key_path.read_text(encoding="utf-8"))

    assert key["total_items"] == 2
    assert "SECRET_RATIONALE_TEXT" not in html
    assert "SECRET_QUOTE_TEXT" not in html
    assert "high confidence" not in html
    assert "needs review" not in html
    assert "item_001" not in html
    assert "orig_rank" not in html
    assert "99591" in html
    assert "NO_SUITABLE_CODE" in html
    assert "都不对" in html
