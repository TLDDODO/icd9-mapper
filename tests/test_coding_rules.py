import json
from pathlib import Path

import pytest

import apply_coding_rules
from coding_rules import check_sequencing

ROOT = Path(__file__).resolve().parents[1]


def rules(codes, titles=None):
    return [i["rule"] for i in check_sequencing(codes, titles)]


@pytest.mark.parametrize("codes, expected", [
    ([], []),
    (["486"], []),
    (["0389", "99591", "486"], []),
    (["038.9", "995.91"], []),
    (["1125", "99592", "78552"], []),
    (["99591", "486"], ["sirs_not_first", "sepsis_needs_infection_code"]),
    (["99591", "0389"], ["sirs_not_first", "sepsis_needs_infection_code"]),
    (["486", "99591"], ["sepsis_needs_infection_code"]),
    (["99593"], ["sirs_not_first"]),
    (["78552"], ["septic_shock_not_first"]),
    (["E8889"], ["e_code_not_first"]),
    (["81220", "E8889"], []),
])
def test_rules(codes, expected):
    assert rules(codes) == expected


def test_manifestation_title():
    titles = {"72701": "Synovitis and tenosynovitis in diseases classified elsewhere"}
    assert rules(["72701"], titles) == ["manifestation_not_first"]
    assert rules(["0999", "72701"], titles) == []


def test_saved_rescoring_is_current():
    saved = json.loads((ROOT / "results/coding_rules_95.json").read_text(encoding="utf-8"))
    assert saved == apply_coding_rules.compute()
