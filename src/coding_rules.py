"""Deterministic ICD-9-CM sequencing checks for an ordered code list.

These rules catch orderings that a title match cannot: a code can describe the text
perfectly and still not be allowed in first position. The checks only report problems.
They never add, remove, or reorder codes; a human coder decides.

Source: ICD-9-CM Official Guidelines for Coding and Reporting and the tabular
"code first" notes (https://stacks.cdc.gov/view/cdc/140851). This is a small subset of
the guidelines, so an empty result does not mean the coding is correct.
"""

from __future__ import annotations

from typing import Iterable, Mapping

SEPSIS_CODES = {"99591", "99592"}
SIRS_CODES = SEPSIS_CODES | {"99590", "99593", "99594"}
SEPTIC_SHOCK = "78552"
# Systemic infection codes that can precede 995.91 / 995.92.
SYSTEMIC_INFECTION_PREFIXES = ("038", "1125", "0031", "0202", "0223", "0362", "0545")
MANIFESTATION_PHRASE = "in diseases classified elsewhere"


def _norm(code: str) -> str:
    return str(code).strip().upper().replace(".", "")


def check_sequencing(
    codes: Iterable[str], titles: Mapping[str, str] | None = None
) -> list[dict[str, str]]:
    """Return sequencing problems for codes listed in reporting order."""
    ordered = [_norm(c) for c in codes]
    if not ordered:
        return []
    titles = titles or {}
    issues: list[dict[str, str]] = []

    def add(rule: str, code: str, message: str) -> None:
        issues.append({"rule": rule, "code": code, "message": message})

    first = ordered[0]
    if first in SIRS_CODES:
        add("sirs_not_first", first,
            f"{first} cannot be listed first; the underlying condition goes before it.")
    elif first == SEPTIC_SHOCK:
        add("septic_shock_not_first", first,
            "78552 cannot be listed first; the systemic infection goes before it.")
    elif first.startswith("E"):
        add("e_code_not_first", first,
            f"{first} is an external-cause code and cannot be listed first; "
            "the injury or condition goes before it.")
    elif MANIFESTATION_PHRASE in titles.get(first, "").lower():
        add("manifestation_not_first", first,
            f"{first} is a manifestation code; the underlying disease goes before it.")

    for idx, code in enumerate(ordered):
        if code in SEPSIS_CODES and not any(
            c.startswith(SYSTEMIC_INFECTION_PREFIXES) for c in ordered[:idx]
        ):
            add("sepsis_needs_infection_code", code,
                f"No systemic infection code is listed before {code}. "
                "If the organism is not documented, that is usually 0389.")
    return issues
