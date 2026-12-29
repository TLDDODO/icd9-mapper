import json
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

import embedder
import human_review
import predict

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_retrieval(monkeypatch):
    state = {"score": 0.92, "code": "486"}

    class Crosswalk:
        def lookup(self, code):
            return "no map"

    monkeypatch.setattr(predict, "ICD10Crosswalk", Crosswalk)
    monkeypatch.setattr(embedder, "MiniLMEmbedder", lambda: object())
    monkeypatch.setattr(predict, "load_dictionary", lambda path: pd.DataFrame(
        {"icd9_code": ["486", "99591"],
         "long_title": ["Pneumonia, organism unspecified", "Sepsis"]}
    ))
    monkeypatch.setattr(predict, "build_code_index", lambda *a, **kw: (["486", "99591"], None))
    monkeypatch.setattr(predict, "retrieve_codes", lambda *a, **kw: [[
        {"label": state["code"], "score": state["score"]}
    ]])
    return state


@pytest.mark.parametrize("score, options, expected", [
    (0.92, {}, "high confidence"),
    (0.99, {}, "high confidence"),
    (0.9199, {}, "needs review"),
    (0.92, {"threshold": 0.95}, "needs review"),
    (0.80, {"threshold": 0.70}, "high confidence"),
    (0.0, {"threshold": 0.0}, "high confidence"),
])
def test_prediction_routing(fake_retrieval, capsys, score, options, expected):
    fake_retrieval["score"] = score
    result = predict.predict("PNEUMONIA", **options)
    assert result["routing"] == expected
    predict.print_prediction(result)
    out = capsys.readouterr().out
    assert f"routing: {expected}" in out
    assert "Human confirmation is required" in out


def test_sepsis_first_needs_review_despite_perfect_score(fake_retrieval, capsys):
    fake_retrieval.update(score=1.0, code="99591")
    result = predict.predict("SEPSIS")
    assert result["routing"] == "needs review"
    predict.print_prediction(result)
    assert "coding issue: 99591 cannot be listed first" in capsys.readouterr().out


@pytest.mark.parametrize("extra, expected", [
    ([], "high confidence"),
    (["--threshold", "0.95"], "needs review"),
])
def test_cli_routing(fake_retrieval, monkeypatch, capsys, extra, expected):
    monkeypatch.setattr(sys, "argv", ["main.py", "--predict", "PNEUMONIA", "--json"] + extra)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out)["routing"] == expected


@pytest.mark.parametrize("threshold", [float("nan"), float("inf")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        predict.predict("SEPSIS", threshold=threshold)


def test_dictionary_review_hides_answer_until_choice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(human_review, "REVIEW_LOG_PATH", str(tmp_path / "review.csv"))

    def choose(prompt):
        assert "Hidden gold chapter" not in capsys.readouterr().out
        return "1"

    monkeypatch.setattr("builtins.input", choose)
    df = pd.DataFrame({"long_title": ["Example"], "chapter": ["Hidden gold chapter"]})
    human_review.run_review_session(
        df, [[{"rank": 1, "chapter": "Suggested chapter", "score": 0.8}]],
        text_col="long_title", label_col="chapter",
    )
    assert "Hidden gold chapter" in capsys.readouterr().out
