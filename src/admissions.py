"""Admissions benchmark: free-text diagnoses to ICD-9 codes."""

import gc
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_abbreviations import CLINICAL_ABBREVIATIONS
from non_diagnosis_terms import NO_DIAGNOSIS, filter_segments
from preprocess import icd9_to_chapter
from retriever import batch_retrieve

TOP_K = 5
CACHE_VERSION = 1

_ABBREVIATIONS = {k.upper(): v for k, v in CLINICAL_ABBREVIATIONS.items()}


def _abbreviation_pattern():
    parts = []
    for key in sorted(_ABBREVIATIONS, key=lambda x: (-len(x), x)):
        body = re.escape(key).replace(r"\ ", r"\s+")
        body = body.replace(" ", r"\s+")
        # Abbreviations ending in a slash (W/) may be attached to the next word.
        end = "" if key.endswith("/") else r"(?![A-Za-z0-9])"
        parts.append(f"(?:{body}){end}")
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + ")", re.IGNORECASE)


_PATTERN = _abbreviation_pattern()


def _missing(value) -> bool:
    return not isinstance(value, str) or not value.strip()


def read_csv(path) -> pd.DataFrame:
    # Keep ICD-9 codes as strings so leading zeros are preserved.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def normalize_code(code: str) -> str:
    return code.strip().upper()


def icd9_prefix(code: str) -> str:
    """Three-digit category: E + 3 digits; numeric or V codes use 3 characters."""
    code = normalize_code(code).replace(".", "")
    return code[:4] if code.startswith("E") else code[:3]


def expand_abbreviations(text: str) -> str:
    def replace(match):
        key = re.sub(r"\s+", " ", match.group(0).upper())
        return f" {_ABBREVIATIONS[key]} "
    return _PATTERN.sub(replace, text)


def preprocess_diagnosis(text: str) -> list[str]:
    """Expand abbreviations before splitting, protecting slash abbreviations."""
    if _missing(text):
        return []
    expanded = expand_abbreviations(text)
    parts = re.split(r"[;/\\,|\r\n]+", expanded)
    result = []
    for part in parts:
        part = part.lower()
        part = re.sub(r"[^a-z0-9\s\-]", " ", part)
        part = re.sub(r"\s+", " ", part).strip(" -")
        if part and part not in result:
            result.append(part)
    if not result:
        result = [re.sub(r"\s+", " ", text.lower()).strip()]
    return filter_segments(result)


def load_admissions(admissions_path, diagnoses_path):
    admissions = read_csv(admissions_path)
    diagnoses = read_csv(diagnoses_path)

    if admissions["hadm_id"].duplicated().any():
        raise ValueError("ADMISSIONS.csv contains duplicate hadm_id values.")

    primary = {}
    all_codes = {}
    for row in diagnoses.itertuples(index=False):
        if _missing(row.icd9_code):
            continue
        code = normalize_code(row.icd9_code)
        codes = all_codes.setdefault(row.hadm_id, [])
        if code not in codes:
            codes.append(code)
        seq = row.seq_num.strip()
        try:
            is_primary = bool(seq) and float(seq) == 1
        except ValueError:
            is_primary = False
        if is_primary:
            if row.hadm_id in primary and primary[row.hadm_id] != code:
                raise ValueError(f"Conflicting primary diagnoses for hadm_id {row.hadm_id}.")
            primary[row.hadm_id] = code

    counts = {
        "total_admissions": len(admissions),
        "missing_text": 0,
        "missing_primary_label": 0,
        "missing_both": 0,
        "dropped_total": 0,
        "evaluated": 0,
    }
    records = []
    for row in admissions.itertuples(index=False):
        no_text = _missing(row.diagnosis)
        no_label = row.hadm_id not in primary
        counts["missing_text"] += int(no_text)
        counts["missing_primary_label"] += int(no_label)
        counts["missing_both"] += int(no_text and no_label)
        if no_text or no_label:
            counts["dropped_total"] += 1
            continue
        code = primary[row.hadm_id]
        records.append({
            "hadm_id": row.hadm_id,
            "diagnosis": row.diagnosis,
            "queries": preprocess_diagnosis(row.diagnosis),
            "primary_code": code,
            "primary_chapter": icd9_to_chapter(code),
            "all_codes": all_codes.get(row.hadm_id, []),
        })
    counts["evaluated"] = len(records)
    print("[Admissions] Join and filtering counts:")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    if not records:
        raise ValueError("No admissions remain after filtering.")
    return records, counts


class QueryEmbeddingCache:
    """Reuse query embeddings across both indexes and repeated retrieval."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.cache = {}

    def encode(self, texts, batch_size=64):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            vectors = self.embedder.encode(missing, batch_size=batch_size)
            for text, vector in zip(missing, vectors):
                self.cache[text] = vector
        return np.vstack([self.cache[t] for t in texts])


def encode_sorted(embedder, texts):
    """Encode similar-length texts together to reduce padding; restore order."""
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    vectors = np.asarray(embedder.encode([texts[i] for i in order]), dtype=np.float32)
    restored = np.empty_like(vectors)
    restored[order] = vectors
    return restored


def load_dictionary(path) -> pd.DataFrame:
    df = read_csv(path)
    df["icd9_code"] = df["icd9_code"].map(normalize_code)
    if df["icd9_code"].duplicated().any():
        raise ValueError("D_ICD_DIAGNOSES.csv contains duplicate ICD-9 codes.")
    if df["long_title"].map(_missing).any():
        raise ValueError("D_ICD_DIAGNOSES.csv contains an empty long_title.")
    return df


def build_code_index(embedder, dictionary: pd.DataFrame, model_key: str,
                     model_name: str, cache_dir="data/cache"):
    codes = dictionary["icd9_code"].tolist()
    titles = dictionary["long_title"].tolist()
    metadata = {
        "version": CACHE_VERSION,
        "model": model_name,
        "preprocessing": "original long_title",
        "sha256": hashlib.sha256(
            json.dumps(list(zip(codes, titles)), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / f"{model_key}_icd9_codes.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if json.loads(str(cached["metadata"].item())) == metadata:
                    embeddings = cached["embeddings"]
                    if embeddings.ndim == 2 and embeddings.shape[0] == len(codes):
                        print(f"[Index] Loaded {len(codes)} code embeddings from {cache_path}.")
                        return codes, embeddings
        except (OSError, ValueError, KeyError, EOFError) as exc:
            print(f"[Index] Ignoring unreadable cache {cache_path}: {exc}")

    print(f"[Index] Building code index from all {len(codes)} long_title entries...")
    embeddings = encode_sorted(embedder, titles)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, embeddings=embeddings, metadata=np.array(json.dumps(metadata)))
    tmp_path.replace(cache_path)
    print(f"[Index] Saved code index to {cache_path}.")
    return codes, embeddings


def retrieve_merged(records, embedder, labels, embeddings, k=TOP_K):
    """Retrieve each sub-diagnosis separately; merge by maximum score per label."""
    unique_queries = list(dict.fromkeys(q for r in records for q in r["queries"]))
    total = len(labels)
    depth = min(total, max(k, 20))

    while True:
        # Chunk queries to limit memory used by the similarity matrix.
        retrieved = {}
        for start in range(0, len(unique_queries), 128):
            chunk = unique_queries[start:start + 128]
            results = batch_retrieve(chunk, embedder, labels, embeddings, k=depth)
            retrieved.update(zip(chunk, results))

        merged_all = []
        complete = True
        for record in records:
            merged = {}
            for query in record["queries"]:
                for item in retrieved[query]:
                    label = item["chapter"]
                    score = item["score"]
                    if label not in merged or score > merged[label]["score"]:
                        merged[label] = {
                            "label": label,
                            "score": score,
                            "matched_query": query,
                        }
            ranked = sorted(merged.values(), key=lambda x: (-x["score"], x["label"]))[:k]

            # An omitted candidate could affect the result only if its score is
            # at least the score of the last retained candidate.
            if depth < total:
                cutoff = ranked[-1]["score"] if len(ranked) == k else float("-inf")
                for query in record["queries"]:
                    items = retrieved[query]
                    if items and items[-1]["score"] >= cutoff:
                        complete = False
                        break
            merged_all.append(ranked)
        if complete:
            return merged_all
        depth = min(total, depth * 2)


HISTORY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:history|h/o|hx|fhx)(?![A-Za-z0-9])", re.IGNORECASE
)
HISTORY_TITLE_PATTERN = re.compile(r"personal history|family history", re.IGNORECASE)


def mentions_history(raw_text: str) -> bool:
    raw_text = raw_text or ""
    return bool(
        HISTORY_PATTERN.search(raw_text)
        or HISTORY_PATTERN.search(expand_abbreviations(raw_text))
    )


def is_history_code(code: str, title: str) -> bool:
    return code.upper().startswith("V") and bool(HISTORY_TITLE_PATTERN.search(title or ""))


def demote_history(candidates, titles, demote=True):
    """Stable partition: history V-codes go after all other candidates."""
    if not demote:
        return list(candidates)
    normal, history = [], []
    for c in candidates:
        code = c["label"]
        (history if is_history_code(code, titles.get(code, "")) else normal).append(c)
    return normal + history


def _round_robin(lists, k, seen=None):
    seen = set() if seen is None else seen
    positions = [0] * len(lists)
    merged = []
    while len(merged) < k:
        progressed = False
        for i, candidates in enumerate(lists):
            while positions[i] < len(candidates) and candidates[positions[i]]["label"] in seen:
                positions[i] += 1
            if positions[i] >= len(candidates):
                continue
            c = candidates[positions[i]]
            positions[i] += 1
            seen.add(c["label"])
            merged.append(dict(c))
            progressed = True
            if len(merged) == k:
                break
        if not progressed:
            break
    return merged


def merge_code_candidates(raw_text, per_query, titles, k=TOP_K):
    """Round-robin across sub-diagnoses, demoting unmentioned history V-codes.

    per_query: list of (query, ranked retriever results).
    On each turn a sub-diagnosis contributes its next unseen code.
    """
    demote = not mentions_history(raw_text)
    lists = []
    for query, items in per_query:
        candidates = [
            {"label": item["chapter"], "score": item["score"], "matched_query": query}
            for item in items
        ]
        lists.append(demote_history(candidates, titles, demote))

    if not demote:
        return _round_robin(lists, k)

    normal_lists, history_lists = [], []
    for candidates in lists:
        normal, history = [], []
        for c in candidates:
            target = history if is_history_code(c["label"], titles.get(c["label"], "")) else normal
            target.append(c)
        normal_lists.append(normal)
        history_lists.append(history)
    seen = set()
    merged = _round_robin(normal_lists, k, seen)
    if len(merged) < k:
        merged += _round_robin(history_lists, k - len(merged), seen)
    return demote_history(merged, titles, demote)


def retrieve_codes(records, embedder, codes, embeddings, titles, k=TOP_K):
    unique_queries = list(dict.fromkeys(q for r in records for q in r["queries"]))
    total = len(codes)
    depth = min(total, max(k, 50))
    while True:
        retrieved = {}
        for start in range(0, len(unique_queries), 128):
            chunk = unique_queries[start:start + 128]
            results = batch_retrieve(chunk, embedder, codes, embeddings, k=depth)
            retrieved.update(zip(chunk, results))

        complete = True
        merged_all = []
        for record in records:
            per_query = [(q, retrieved[q]) for q in record["queries"]]
            merged_all.append(merge_code_candidates(record["diagnosis"], per_query, titles, k))
            if depth < total:
                demote = not mentions_history(record["diagnosis"])
                for _, items in per_query:
                    available = sum(
                        1 for item in items
                        if not (demote and is_history_code(item["chapter"], titles.get(item["chapter"], "")))
                    )
                    if available < k:
                        complete = False
        if complete:
            return merged_all
        depth = min(total, depth * 2)


def unique_chapters(predictions, limit=3):
    chapters = []
    for p in predictions:
        if p["chapter"] not in chapters:
            chapters.append(p["chapter"])
        if len(chapters) == limit:
            break
    return chapters


def run_admissions(use_minilm=True, use_clinicalbert=True, results_dir="results",
                   run_name="after_nondiag"):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise ValueError("Run name may contain only letters, digits, underscores and hyphens.")
    if run_name in {"before_ab", "after_ab"}:
        raise ValueError(f"Run name '{run_name}' is reserved for preserved earlier results.")
    from embedder import MiniLMEmbedder, ClinicalBERTEmbedder, build_chapter_index

    records, counts = load_admissions(
        "data/raw/ADMISSIONS.csv", "data/raw/DIAGNOSES_ICD.csv"
    )
    dictionary = load_dictionary("data/raw/D_ICD_DIAGNOSES.csv")
    titles = dict(zip(dictionary["icd9_code"], dictionary["long_title"]))
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    models = []
    if use_minilm:
        models.append(("minilm", "MiniLM", MiniLMEmbedder, "all-MiniLM-L6-v2"))
    if use_clinicalbert:
        models.append(("clinicalbert", "ClinicalBERT", ClinicalBERTEmbedder,
                       ClinicalBERTEmbedder.MODEL_NAME))

    summary = []
    for key, name, factory, model_name in models:
        print(f"\n===== {name}: admissions =====")
        embedder = factory()
        codes, code_embeddings = build_code_index(embedder, dictionary, key, model_name)
        queries = QueryEmbeddingCache(embedder)
        code_results = retrieve_codes(records, queries, codes, code_embeddings, titles, k=TOP_K)

        chapter_names, chapter_embeddings = build_chapter_index(embedder, include_e_codes=False)
        baseline_results = retrieve_merged(
            records, queries, chapter_names, chapter_embeddings, k=3
        )

        output = []
        for record, code_preds, baseline in zip(records, code_results, baseline_results):
            predictions = []
            for rank, p in enumerate(code_preds, start=1):
                predictions.append({
                    "rank": rank,
                    "icd9_code": p["label"],
                    "title": titles[p["label"]],
                    "chapter": icd9_to_chapter(p["label"]),
                    "score": p["score"],
                    "matched_query": p["matched_query"],
                })
            chapters = unique_chapters(predictions, 3)
            baseline_preds = [
                {"rank": rank, "chapter": p["label"], "score": p["score"]}
                for rank, p in enumerate(baseline, start=1)
            ]
            baseline_chapters = [p["chapter"] for p in baseline_preds]
            truth = record["primary_chapter"]
            predicted_prefixes = {icd9_prefix(p["icd9_code"]) for p in predictions}
            any_prefixes = {icd9_prefix(c) for c in record["all_codes"]}
            output.append({
                **record,
                "status": "ok" if record["queries"] else NO_DIAGNOSIS,
                "primary_title": titles.get(record["primary_code"]),
                "predictions": predictions,
                "predicted_chapters": chapters,
                "baseline_predictions": baseline_preds,
                "hits": {
                    "chapter_top1": bool(chapters[:1] and chapters[0] == truth),
                    "chapter_top3": truth in chapters,
                    "prefix_top5": icd9_prefix(record["primary_code"]) in predicted_prefixes,
                    "any_code_prefix_top5": bool(predicted_prefixes & any_prefixes),
                    "baseline_chapter_top1": bool(
                        baseline_chapters[:1] and baseline_chapters[0] == truth
                    ),
                    "baseline_chapter_top3": truth in baseline_chapters,
                },
            })

        n = len(output)
        hit_counts = {
            metric: sum(int(row["hits"][metric]) for row in output)
            for metric in output[0]["hits"]
        }
        metrics = {metric: count / n for metric, count in hit_counts.items()}
        result = {
            "model": name,
            "model_name": model_name,
            "n_samples": n,
            "n_indexed_codes": len(codes),
            "data_counts": counts,
            "definitions": {
                "merge": "Round-robin across sub-diagnoses, deduplicated by ICD-9 code. Personal/family history V-codes are demoted unless the admission text mentions history.",
                "chapter_top3": "First three unique chapters among the top five predicted codes, in rank order.",
                "prefix": "E codes: E plus three digits (first four characters). Numeric and V codes: first three characters.",
                "baseline": "Original 18 chapter prototypes, using the same preprocessed sub-diagnoses and maximum-score merging.",
                "non_diagnosis": "Hospital workflow terms are removed before retrieval. Inputs with no remaining diagnosis return no diagnosis found and count as misses; they remain in the denominator.",
            },
            "no_diagnosis_found": sum(not record["queries"] for record in records),
            "metrics": metrics,
            "hit_counts": hit_counts,
        }
        with open(Path(results_dir) / f"{key}_admissions_{run_name}_eval.json", "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        with open(Path(results_dir) / f"{key}_admissions_{run_name}_predictions.json", "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
            f.write("\n")

        summary.append((name, "Code index", metrics["chapter_top1"], metrics["chapter_top3"],
                        f'{metrics["prefix_top5"]:.4f}', f'{metrics["any_code_prefix_top5"]:.4f}'))
        summary.append((name, "Chapter prototypes", metrics["baseline_chapter_top1"],
                        metrics["baseline_chapter_top3"], "N/A", "N/A"))
        del embedder, queries, code_embeddings, chapter_embeddings
        gc.collect()

    print(f"\nADMISSIONS COMPARISON (n={len(records)})")
    print(f"{'Model':<15} {'Index':<20} {'Ch Top-1':>9} {'Ch Top-3':>9} {'Prefix@5':>9} {'Any@5':>9}")
    for name, index, c1, c3, p5, a5 in summary:
        print(f"{name:<15} {index:<20} {c1:>9.4f} {c3:>9.4f} {p5:>9} {a5:>9}")
    print(f"[Main] Admissions results saved to ./{results_dir}/")
