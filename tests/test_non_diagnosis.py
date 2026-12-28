import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import predict
import review_app
from admissions import preprocess_diagnosis, retrieve_codes, retrieve_merged

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("text, expected", [
    ("SYNCOPE;TELEMETRY", ["syncope"]),
    ("ESOPHAGEAL CANCER/SDA", ["esophageal cancer"]),
    ("PULMONARY EDEMA\\CATH", ["pulmonary edema"]),
    ("CHEST PAIN/ CATH", ["chest pain"]),
    ("CAROTID STENOSIS,PRE HYDRATION", ["carotid stenosis"]),
    ("CAROTID STENOSIS PRE-HYDRATION", ["carotid stenosis"]),
    ("SDA CHEST PAIN", ["chest pain"]),
    ("PNEUMONIA TELEMETRY", ["pneumonia"]),
    ("PNEUMONIA (TELEMETRY)", ["pneumonia"]),
    ("CHEST PAIN FOR CARDIAC CATH", ["chest pain"]),
    ("ADMISSION FOR SEPSIS", ["sepsis"]),
    ("F/U FOR CHF", ["congestive heart failure"]),
    ("SEPSIS; R/O", ["sepsis"]),
])
def test_removes_workflow_terms(text, expected):
    assert preprocess_diagnosis(text) == expected


@pytest.mark.parametrize("text", [
    "CATH", "SDA", "TELEMETRY", "PRE HYDRATION", "PRE-HYDRATION",
    "PREHYDRATION", "SDA; TELEMETRY", "SAME DAY ADMISSION",
    "OBSERVATION / MONITORING", "DIRECT ADMIT", "R/O", "RULE OUT",
    "S/P", "STATUS POST", "S/P CATH", "F/U", "ICU; FLOOR; BED",
    "STATUS", "LABS; TRANSFUSION; INFUSION",
])
def test_workflow_only_input_has_no_queries(text):
    assert preprocess_diagnosis(text) == []


@pytest.mark.parametrize("text, expected", [
    ("SEPSIS", "sepsis"),
    ("STROKE/TIA", "stroke"),
    ("ALTERED MENTAL STATUS", "altered mental status"),
    ("AMS", "altered mental status"),
    ("STATUS EPILEPTICUS", "status epilepticus"),
    ("STATUS ASTHMATICUS", "status asthmaticus"),
    ("TRANSFUSION REACTION", "transfusion reaction"),
    ("INFUSION REACTION", "infusion reaction"),
    ("CATHETER INFECTION", "catheter infection"),
    ("DEHYDRATION", "dehydration"),
    ("FLOOR OF MOUTH CANCER", "floor of mouth cancer"),
    ("ICU DELIRIUM", "icu delirium"),
    ("DECREASED CREATININE CLEARANCE", "decreased creatinine clearance"),
    ("S/P FALL", "status post fall"),
    ("R/O MI", "rule out myocardial infarction"),
    ("CABG", "coronary artery bypass graft"),
    ("MVR", "mitral valve replacement"),
    ("AVR", "aortic valve replacement"),
])
def test_preserves_clinical_conditions(text, expected):
    assert preprocess_diagnosis(text)[0] == expected


def test_no_diagnosis_prediction_skips_retrieval(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("Retrieval must not run when no diagnosis remains.")
    monkeypatch.setattr(predict, "retrieve_codes", fail)
    monkeypatch.setattr(predict, "ICD10Crosswalk", fail)
    result = predict.predict("SDA; TELEMETRY", threshold=0.5)
    assert result["status"] == "no diagnosis found"
    assert result["candidates"] == []
    assert result["sub_diagnoses"] == []
    assert result["routing"] == "no diagnosis found"
    predict.print_prediction(result)
    assert capsys.readouterr().out.strip() == "no diagnosis found"
    predict.print_prediction(result, as_json=True)
    assert json.loads(capsys.readouterr().out)["status"] == "no diagnosis found"


def test_cli_no_diagnosis():
    run = subprocess.run(
        [sys.executable, "main.py", "--predict", "SDA; TELEMETRY"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "no diagnosis found"


def test_batch_retrieval_skips_empty_queries():
    class Embedder:
        def __init__(self):
            self.seen = []
        def encode(self, texts, batch_size=64):
            self.seen.extend(texts)
            return np.ones((len(texts), 1), dtype=np.float32)

    records = [
        {"diagnosis": "SDA", "queries": preprocess_diagnosis("SDA")},
        {"diagnosis": "SEPSIS;TELEMETRY", "queries": preprocess_diagnosis("SEPSIS;TELEMETRY")},
    ]
    embedder = Embedder()
    codes = ["001", "002"]
    embeddings = np.ones((2, 1), dtype=np.float32)
    result = retrieve_codes(records, embedder, codes, embeddings, {"001": "A", "002": "B"}, k=2)
    assert result[0] == []
    assert len(result[1]) == 2
    assert embedder.seen == ["sepsis"]
    baseline = retrieve_merged(records[:1], embedder, ["A", "B"], embeddings, k=2)
    assert baseline == [[]]


def test_delta_review_preserves_ids_and_excludes_empty(tmp_path, monkeypatch):
    def record(text, codes):
        return {
            "diagnosis": text,
            "status": "ok" if codes else "no diagnosis found",
            "primary_code": "SECRET",
            "predictions": [
                {"rank": i + 1, "icd9_code": c, "title": "Title " + c, "score": 0.9}
                for i, c in enumerate(codes)
            ],
        }
    before = [
        record("UNCHANGED", ["001", "002"]),
        record("CHANGED", ["001", "002"]),
        record("REORDERED", ["001", "002"]),
        record("SDA", ["001", "002"]),
    ]
    after = [
        record("UNCHANGED", ["001", "002"]),
        record("CHANGED", ["001", "003"]),
        record("REORDERED", ["002", "001"]),
        record("SDA", []),
    ]
    b, a = tmp_path / "before.json", tmp_path / "after.json"
    b.write_text(json.dumps(before))
    a.write_text(json.dumps(after))
    out, diff = tmp_path / "delta.html", tmp_path / "diff.json"
    monkeypatch.setattr(sys, "argv", [
        "review_app.py", "--predictions", str(a), "--only-changed", str(b),
        "--diff-output", str(diff), "--standalone", str(out),
    ])
    review_app.main()
    html = out.read_text()
    payload = json.loads(re.search(
        r'<script id="review-data" type="application/json">(.*?)</script>', html, re.S
    ).group(1))
    assert [i["item_id"] for i in payload["items"]] == ["item_002", "item_003"]
    assert payload["exportFilename"] == "llm_review_delta_annotations.csv"
    assert payload["noDiagnosis"] == [{"item_id": "item_004", "raw_diagnosis": "SDA"}]
    assert "SECRET" not in html
    assert '"score"' not in html and '"rank"' not in html
    assert json.loads(diff.read_text())["changed_count"] == 3
