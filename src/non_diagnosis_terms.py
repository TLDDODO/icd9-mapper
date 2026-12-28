"""General hospital workflow terms that do not themselves describe a diagnosis.

Written from general clinical workflow knowledge. Major surgical and therapeutic
procedures that are commonly recorded as admission reasons (for example CABG,
MVR and AVR) are intentionally not included.
"""

import re

NO_DIAGNOSIS = "no diagnosis found"

# Workflow tags that can be removed wherever they occur as modifiers.
WORKFLOW_MODIFIERS = [
    # Catheterization
    "cath", "caths", "cardiac cath", "heart cath", "coronary cath",
    "left heart cath", "right heart cath", "cath lab",
    "catheterization", "cardiac catheterization", "heart catheterization",
    "coronary catheterization", "left heart catheterization",
    "right heart catheterization",
    # Admission and disposition
    "sda", "same day admit", "same day admission", "same day adm",
    "direct admit", "direct admission", "elective admit", "elective admission",
    "scheduled admission", "inpatient admission", "hospital admission",
    "admission", "admit", "admitted", "readmission",
    # Monitoring
    "telemetry", "tele", "cardiac telemetry", "telemetry monitoring",
    "monitoring", "cardiac monitoring", "continuous monitoring",
    "observation", "observation status", "obs unit", "observation unit",
    # Hydration and treatment orders
    "pre hydration", "prehydration", "pre-hydration", "hydration",
    "iv hydration", "intravenous hydration", "post hydration", "posthydration",
    "iv fluids", "intravenous fluids",
    "transfusion", "transfusions", "blood transfusion",
    "infusion", "infusions", "iv infusion",
    # Assessment and administrative workflow
    "evaluation", "eval", "workup", "work up", "work-up",
    "follow up", "follow-up", "followup", "f/u",
    "consult", "consultation", "clearance", "medical clearance",
    "preoperative clearance", "preop clearance", "pre-op clearance",
    "cardiac clearance", "surgical clearance",
    "transfer", "transferred", "routine", "screening", "procedure",
    "plan", "hold", "psychiatric hold", "psych hold",
    "icu", "micu", "sicu", "ccu", "icu admission", "floor", "bed",
    "check", "checkup", "check-up", "test", "tests", "labs", "lab",
    "lab work", "labwork", "blood work", "bloodwork",
    "discharge planning", "disposition", "placement",
    "nothing by mouth", "npo",
]

# Administrative words that are also integral parts of many clinical phrases.
# These are removed only when an entire segment consists of workflow terms,
# or when they are explicitly linked to a diagnosis (for example "X for ...").
CONTEXT_SENSITIVE = {
    "clearance", "transfer", "transferred", "routine", "screening",
    "procedure", "plan", "hold", "icu", "micu", "sicu", "ccu", "floor", "bed",
    "check", "test", "tests", "labs", "lab",
    "transfusion", "transfusions", "blood transfusion", "infusion", "infusions",
    "iv infusion", "placement", "admission",
}

# Removed only when nothing else remains in the segment.
STANDALONE_ONLY = [
    "status", "rule out", "r/o", "status post", "s/p",
]

NON_DIAGNOSIS_TERMS = list(dict.fromkeys(WORKFLOW_MODIFIERS + STANDALONE_ONLY))

# Clinical expressions in which a workflow word is part of the condition itself.
PROTECTED_PHRASES = [
    "altered mental status", "mental status", "status epilepticus",
    "status asthmaticus", "status migrainosus", "status dystonicus",
    "performance status", "neurological status", "functional status",
    "floor of mouth", "pelvic floor", "orbital floor", "floor fracture",
    "bed sore", "bed sores", "bed wetting",
    "creatinine clearance", "renal clearance", "mucociliary clearance",
    "decreased clearance", "delayed clearance", "impaired clearance",
    "abnormal labs", "abnormal lab", "abnormal test", "abnormal tests",
    "positive test", "negative test", "positive screening",
    "stress test", "liver function test", "liver function tests",
    "abnormal liver function test", "abnormal liver function tests",

]

_COMPLICATION = (
    r"(?:reactions?|complications?|infections?|injur(?:y|ies)|toxicity|"
    r"overload|errors?|associated|related|induced|delirium|psychosis|"
    r"neuropathy|myopathy|weakness|acquired|site|thrombosis|occlusion|"
    r"adverse|failure|ulcers?|sores?)"
)

_CONNECTORS = {
    "for", "and", "with", "to", "on", "in", "pending", "awaiting",
    "undergoing", "scheduled", "planned", "before", "prior", "pre",
    "of", "the", "a", "an", "at", "or",
}


def _pattern(terms):
    parts = []
    for term in sorted(set(terms), key=lambda x: (-len(x), x)):
        words = re.split(r"[\s-]+", term.lower())
        parts.append(r"[\s-]+".join(re.escape(w) for w in words))
    return re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(parts) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )


_ALL = _pattern(NON_DIAGNOSIS_TERMS)
_MODIFIERS = _pattern(WORKFLOW_MODIFIERS)
_PROTECTED = _pattern(PROTECTED_PHRASES)


def _canonical(text):
    return re.sub(r"[\s-]+", " ", text.lower()).strip()


_CONTEXT = {_canonical(t) for t in CONTEXT_SENSITIVE}


def _clean(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -")


def _tokens(text):
    return [t for t in re.split(r"[\s-]+", text.lower()) if t]


def _only_connectors(text):
    return all(t in _CONNECTORS for t in _tokens(text))


def _protected_spans(segment):
    spans = [m.span() for m in _PROTECTED.finditer(segment)]
    for m in _ALL.finditer(segment):
        after = segment[m.end():]
        comp = re.match(r"[\s-]+" + _COMPLICATION + r"(?![a-z0-9])", after)
        if comp:
            spans.append((m.start(), m.end() + comp.end()))
        # "reaction to transfusion", "complication of catheterization", etc.
        before = segment[:m.start()]
        pre = re.search(
            r"(?<![a-z0-9])(?:reactions?|complications?|infections?|adverse effects?|"
            r"injur(?:y|ies)|toxicity)\s+(?:to|of|from|after|due to|following|with)\s+$",
            before,
        )
        if pre:
            spans.append((pre.start(), m.end()))
    return spans


def _overlaps(span, spans):
    return any(span[0] < end and start < span[1] for start, end in spans)


def filter_segment(segment: str) -> str:
    """Return the diagnostic remainder of one normalized sub-diagnosis."""
    if not segment:
        return ""
    protected = _protected_spans(segment)
    matches = [m for m in _ALL.finditer(segment) if not _overlaps(m.span(), protected)]
    if not matches:
        return segment

    # Entire segment consists of workflow terms (and connecting words).
    remainder = []
    last = 0
    for m in matches:
        remainder.append(segment[last:m.start()])
        last = m.end()
    remainder.append(segment[last:])
    if _only_connectors(" ".join(remainder)):
        return ""

    # Remove workflow modifiers. Context-sensitive words are removed only at
    # the edges or when explicitly introduced by a workflow connector.
    pieces = []
    last = 0
    removed = False
    for m in matches:
        term = _canonical(m.group(0))
        if term in {_canonical(t) for t in STANDALONE_ONLY}:
            continue
        before = segment[:m.start()]
        after = segment[m.end():]
        at_start = _only_connectors(before)
        at_end = _only_connectors(after)
        linked_before = re.search(
            r"(?:^|[\s-])(?:for|pending|awaiting|undergoing|scheduled for|planned for)[\s-]+$",
            before,
        )
        linked_after = re.match(r"[\s-]+(?:for|due to|because of)[\s-]+", after)

        if term in _CONTEXT:
            # Leading context-sensitive word directly modifying a noun is often
            # part of a clinical expression; require a connector in that case.
            allowed = bool(linked_before or (at_start and linked_after))
            if at_end and not at_start:
                allowed = True
            if at_start and term in {"routine", "screening", "admission", "transfer"} and linked_after:
                allowed = True
            # A trailing word is safe only if it is not a qualifier such as
            # "abnormal ..."; protected phrases were excluded above.
            if not allowed:
                continue

        start, end = m.span()
        # Consume an adjacent connector that only attached this workflow tag.
        if linked_before:
            start = linked_before.start()
        elif at_start and linked_after:
            end = m.end() + linked_after.end()
        else:
            trailing_connector = re.search(r"[\s-]+(?:and|with|on|in|to)[\s-]+$", before)
            leading_connector = re.match(r"[\s-]+(?:and|with)[\s-]+", after)
            if trailing_connector and at_end:
                start = trailing_connector.start()
            elif leading_connector and at_start:
                end = m.end() + leading_connector.end()

        start = max(start, last)
        pieces.append(segment[last:start])
        pieces.append(" ")
        last = end
        removed = True

    if not removed:
        return segment
    pieces.append(segment[last:])
    result = _clean("".join(pieces))

    # If only a dangling qualifier remains, e.g. "status post cath".
    if not result or _only_connectors(result):
        return ""
    if _canonical(result) in {_canonical(t) for t in STANDALONE_ONLY}:
        return ""
    return result


def filter_segments(segments):
    result = []
    for segment in segments:
        filtered = filter_segment(segment)
        if filtered and filtered not in result:
            result.append(filtered)
    return result
