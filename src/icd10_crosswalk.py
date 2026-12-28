"""Official CMS FY2018 ICD-9-CM to ICD-10-CM diagnosis crosswalk."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEM = ROOT / "data/raw/2018_I9gem.txt"
DEFAULT_DESCRIPTIONS = ROOT / "data/raw/icd10cm_codes_2018.txt"


def normalize_icd9(code: str) -> str:
    return str(code).strip().upper().replace(".", "")


def format_icd10(code: str) -> str:
    code = code.replace(".", "")
    return code[:3] + "." + code[3:] if len(code) > 3 else code


class ICD10Crosswalk:
    def __init__(self, gem_path=DEFAULT_GEM, descriptions_path=DEFAULT_DESCRIPTIONS):
        self.descriptions = {}
        with open(descriptions_path, encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    raise ValueError(f"Malformed ICD-10 description at line {line_no}")
                self.descriptions[parts[0]] = parts[1].strip()

        self.entries = {}
        self.row_count = 0
        with open(gem_path, encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 3 or len(parts[2]) != 5 or not parts[2].isdigit():
                    raise ValueError(f"Malformed GEM entry at line {line_no}: {line!r}")
                icd9, icd10, flags = parts
                entry = {
                    "icd10_code": icd10,
                    "flags": flags,
                    "approximate": flags[0] == "1",
                    "no_map": flags[1] == "1",
                    "combination": flags[2] == "1",
                    "scenario": int(flags[3]),
                    "choice_list": int(flags[4]),
                }
                self.entries.setdefault(normalize_icd9(icd9), []).append(entry)
                self.row_count += 1

    def lookup(self, code: str):
        """Return all mappings, or the string 'no map'."""
        mapped = []
        for entry in self.entries.get(normalize_icd9(code), []):
            if entry["no_map"]:
                continue
            target = entry["icd10_code"]
            if target not in self.descriptions:
                raise KeyError(f"No CMS 2018 description for ICD-10-CM code {target}")
            mapped.append({
                "icd10_code": format_icd10(target),
                "icd10_title": self.descriptions[target],
                "approximate": entry["approximate"],
                "flags": entry["flags"],
                "combination": entry["combination"],
                "scenario": entry["scenario"],
                "choice_list": entry["choice_list"],
            })
        return mapped if mapped else "no map"


def format_crosswalk(mapping) -> list[str]:
    if mapping == "no map":
        return ["ICD-10-CM: no map"]
    return [
        f'ICD-10-CM: {m["icd10_code"]} {m["icd10_title"]} '
        f'[approximate={"true" if m["approximate"] else "false"}]'
        for m in mapping
    ]
