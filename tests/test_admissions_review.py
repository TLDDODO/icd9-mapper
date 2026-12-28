import csv
import json
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pytest

import admissions
from admissions import merge_code_candidates, retrieve_codes
from icd10_crosswalk import ICD10Crosswalk
import review_app
from score_human_review import score


def ranked(*codes):
    return [{"chapter": c, "score": 0.9 - i * 0.01} for i, c in enumerate(codes)]


TITLES = {
    "001": "Diagnosis A",
    "002": "Diagnosis B",
    "003": "Diagnosis C",
    "004": "Diagnosis D",
    "005": "Diagnosis E",
    "V101": "Personal history of malignant neoplasm",
    "V161": "Family history of malignant neoplasm",
    "V450": "Cardiac pacemaker in situ",
}


def labels(result):
    return [r["label"] for r in result]


def test_round_robin_deduplicates_and_alternates():
    a = ranked("001", "002", "003", "004", "005")
    b = ranked("001", "004", "005", "002", "003")
    b[1]["score"] = 0.42
    result = merge_code_candidates("A; B", [("a", a), ("b", b)], TITLES)
    assert labels(result) == ["001", "004", "002", "005", "003"]
    assert result[0]["matched_query"] == "a"
    assert result[1]["score"] == 0.42
    assert len(set(labels(result))) == 5


@pytest.mark.parametrize("text", [
    "HISTORY OF A", "family history of A", "H/O A", "hx A", "FHX A",
])
def test_history_mentions_preserve_history_codes(text):
    result = merge_code_candidates(text, [("a", ranked("V101", "001", "V161", "002"))], TITLES)
    assert labels(result) == ["V101", "001", "V161", "002"]


@pytest.mark.parametrize("text", ["A; B", "prehistory A", "ahx A", "hx123 A"])
def test_history_codes_demoted_without_history(text):
    result = merge_code_candidates(
        text,
        [
            ("a", ranked("V101", "001", "V450")),
            ("b", ranked("V161", "002", "003")),
        ],
        TITLES,
    )
    assert labels(result) == ["001", "002", "V450", "003", "V101"]


def test_retrieval_expands_when_history_fills_initial_candidates():
    codes = [f"V{i:03d}" for i in range(60)] + ["001", "002", "003", "004", "005"]
    titles = {c: "Personal history of disease" for c in codes[:60]}
    titles.update({c: TITLES[c] for c in codes[60:]})

    class FakeEmbedder:
        def encode(self, texts, batch_size=64):
            return np.ones((len(texts), 1), dtype=np.float32)

    embeddings = np.linspace(1, 0, len(codes), dtype=np.float32).reshape(-1, 1)
    result = retrieve_codes(
        [{"diagnosis": "A", "queries": ["a"]}], FakeEmbedder(), codes, embeddings, titles
    )
    assert labels(result[0]) == ["001", "002", "003", "004", "005"]


@pytest.fixture
def crosswalk(tmp_path):
    gem = tmp_path / "gem.txt"
    gem.write_text(
        "0010  A000    00000\n"
        "101   A690    10000\n"
        "101   A691    00000\n"
        "36570 NoDx    11000\n"
        "E8000 V0001XA 10111\n"
    )
    desc = tmp_path / "desc.txt"
    desc.write_text(
        "A000    Cholera\n"
        "A690    Necrotizing ulcerative stomatitis\n"
        "A691    Other Vincent's infections\n"
        "V0001XA Pedestrian accident\n"
    )
    return ICD10Crosswalk(gem, desc)


def test_crosswalk(crosswalk):
    assert crosswalk.lookup("001.0")[0]["icd10_code"] == "A00.0"
    assert crosswalk.lookup("0010")[0]["approximate"] is False
    many = crosswalk.lookup("101")
    assert [m["icd10_code"] for m in many] == ["A69.0", "A69.1"]
    assert [m["approximate"] for m in many] == [True, False]
    assert many[0]["icd10_title"] == "Necrotizing ulcerative stomatitis"
    assert crosswalk.lookup("36570") == "no map"
    assert crosswalk.lookup("99999") == "no map"
    e = crosswalk.lookup("e800.0")[0]
    assert e["combination"] is True and e["scenario"] == 1 and e["choice_list"] == 1


@pytest.fixture
def review_data(tmp_path):
    records = []
    # Eight unique diagnoses; the first occurs twice.
    for i in range(8):
        records.append({
            "diagnosis": f"Synthetic diagnosis {i}",
            "primary_code": "SECRET",
            "predictions": [
                {"rank": j + 1, "icd9_code": f"00{j+1}", "title": f"Title {j+1}",
                 "score": (8 - i) / 10 - j / 100, "chapter": "SECRET CHAPTER"}
                for j in range(5)
            ],
        })
    records.append(dict(records[0]))
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(records))
    items = review_app.build_items(predictions)
    annotations = tmp_path / "annotations.csv"
    store = review_app.Store(items, annotations)
    updates = []
    for i, item in enumerate(items):
        if i < 2:
            data = {"selected_codes": ["001", "002"], "none_correct": False}
        elif i < 4:
            data = {"selected_codes": ["002"], "none_correct": False}
        else:
            data = {"selected_codes": [], "none_correct": True}
        updates.append((item["item_id"], data))
    store.save(updates)
    return predictions, annotations, items, store


def test_scoring(review_data):
    predictions, annotations, items, store = review_data
    result = score(annotations, predictions, require_complete=True)
    assert result["top1_acceptance"]["unique"] == {"hits": 2, "n": 8, "rate": 0.25}
    assert result["top1_acceptance"]["admission_weighted"]["hits"] == 3
    assert result["top1_acceptance"]["admission_weighted"]["n"] == 9
    assert result["top5_acceptance"]["unique"]["rate"] == 0.5
    assert result["top5_acceptance"]["admission_weighted"]["hits"] == 5
    assert result["confidence"]["25"]["cutoff"] == pytest.approx(0.7)
    assert result["confidence"]["25"]["highest"]["unique"]["rate"] == 1
    assert result["confidence"]["50"]["highest"]["unique"]["rate"] == 0.5
    assert result["confidence"]["75"]["highest"]["unique"]["n"] == 6
    assert result["confidence"]["75"]["remaining"]["unique"]["n"] == 2

    store.save([(items[0]["item_id"], {"selected_codes": [], "none_correct": False})])
    partial = score(annotations, predictions)
    assert partial["reviewed_unique_items"] == 7
    with pytest.raises(ValueError):
        score(annotations, predictions, require_complete=True)


def test_review_is_blind_stable_and_persistent(review_data):
    predictions, annotations, items, store = review_data
    assert len(items) == 8
    assert items[0]["admission_count"] == 2
    assert items == review_app.build_items(predictions)
    html = review_app.render_html(items)
    assert "SECRET" not in html
    assert '"score"' not in html
    assert '"rank"' not in html
    restored = review_app.Store(items, annotations)
    assert restored.rows == store.rows
    with annotations.open(newline="") as f:
        assert next(csv.reader(f)) == review_app.FIELDS
    with pytest.raises(ValueError):
        store.save([(items[0]["item_id"], {"selected_codes": ["001"], "none_correct": True})])


def test_review_server(review_data):
    _, annotations, items, store = review_data
    server = review_app.make_server(store, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(base + "/") as response:
            assert "入院诊断编码复核" in response.read().decode()
        body = json.dumps({"updates": [{
            "item_id": items[0]["item_id"], "selected_codes": [], "none_correct": True
        }]}).encode()
        request = Request(base + "/api/save", data=body, headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            assert response.status == 200
        assert review_app.Store(items, annotations).rows[items[0]["item_id"]]["none_correct"] == "true"
        with urlopen(base + "/export") as response:
            assert "human_review_annotations.csv" in response.headers["Content-Disposition"]
        bad = Request(base + "/api/save", data=body, headers={
            "Content-Type": "application/json", "Origin": "http://example.com"
        })
        with pytest.raises(HTTPError) as exc:
            urlopen(bad)
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
