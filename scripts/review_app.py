#!/usr/bin/env python3
"""Blind local review of admission diagnoses. Uses only the Python standard library."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "results/minilm_admissions_after_ab_predictions.json"
DEFAULT_ANNOTATIONS = ROOT / "results/human_review_annotations.csv"
FIELDS = [
    "item_id", "raw_diagnosis", "admission_count", "selected_codes",
    "none_correct", "display_order", "reviewed_at",
]
SGT = timezone(timedelta(hours=8))


def build_items(predictions_path=DEFAULT_PREDICTIONS):
    """Deduplicate exact diagnosis text and expose only review-safe fields."""
    with open(predictions_path, encoding="utf-8") as f:
        records = json.load(f)
    grouped = {}
    for record in records:
        text = record["diagnosis"]
        if text in grouped:
            grouped[text]["admission_count"] += 1
            continue
        preds = sorted(record["predictions"], key=lambda p: p["rank"])[:5]
        candidates = [{"code": p["icd9_code"], "title": p["title"]} for p in preds]
        seed = int.from_bytes(hashlib.sha256(("icd9-review-v1\0" + text).encode("utf-8")).digest()[:8], "big")
        random.Random(seed).shuffle(candidates)
        item_id = f"item_{len(grouped) + 1:03d}"
        grouped[text] = {
            "item_id": item_id,
            "raw_diagnosis": text,
            "admission_count": 1,
            "candidates": candidates,
        }
    return list(grouped.values())


def compare_predictions(before_path, after_path):
    """Compare ordered top-five codes for unique admission texts."""
    def load(path):
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        first = {}
        for record in records:
            first.setdefault(record["diagnosis"], record)
        return first

    before, after = load(before_path), load(after_path)
    before_items = build_items(before_path)
    after_items = build_items(after_path)
    ids_before = [(i["item_id"], i["raw_diagnosis"]) for i in before_items]
    ids_after = [(i["item_id"], i["raw_diagnosis"]) for i in after_items]
    if ids_before != ids_after:
        raise ValueError("Prediction files do not contain the same unique diagnoses and item IDs.")

    def candidates(record):
        return [
            {"code": p["icd9_code"], "title": p["title"]}
            for p in sorted(record["predictions"], key=lambda p: p["rank"])[:5]
        ]

    changed = []
    for item in before_items:
        text = item["raw_diagnosis"]
        old, new = before[text], after[text]
        old_c, new_c = candidates(old), candidates(new)
        no_diag = new.get("status") == "no diagnosis found" or not new_c
        if [c["code"] for c in old_c] != [c["code"] for c in new_c] or (
            no_diag and old.get("status") != new.get("status")
        ):
            changed.append({
                "item_id": item["item_id"],
                "raw_diagnosis": text,
                "admission_count": item["admission_count"],
                "change": "no diagnosis found" if no_diag else "candidates changed",
                "before_queries": old.get("queries", []),
                "after_queries": new.get("queries", []),
                "before_candidates": old_c,
                "after_candidates": new_c,
            })
    return {
        "before": Path(before_path).name,
        "after": Path(after_path).name,
        "total_unique_items": len(before_items),
        "changed_count": len(changed),
        "review_count": sum(c["change"] == "candidates changed" for c in changed),
        "no_diagnosis_found_count": sum(c["change"] == "no diagnosis found" for c in changed),
        "unchanged_count": len(before_items) - len(changed),
        "changed_items": changed,
    }


def select_delta_items(items, diff):
    by_id = {i["item_id"]: i for i in items}
    selected = []
    for change in diff["changed_items"]:
        item = by_id.get(change["item_id"])
        if item is None or item["raw_diagnosis"] != change["raw_diagnosis"]:
            raise ValueError(f"Diff does not match predictions: {change['item_id']}")
        if not item["candidates"] or change["change"] == "no diagnosis found":
            continue
        current = [c["code"] for c in item["candidates"]]
        expected = [c["code"] for c in change["after_candidates"]]
        if sorted(current) != sorted(expected):
            raise ValueError(f"Diff candidates do not match predictions: {change['item_id']}")
        selected.append(item)
    return selected


def empty_row(item):
    return {
        "item_id": item["item_id"],
        "raw_diagnosis": item["raw_diagnosis"],
        "admission_count": str(item["admission_count"]),
        "selected_codes": "",
        "none_correct": "false",
        "display_order": ";".join(c["code"] for c in item["candidates"]),
        "reviewed_at": "",
    }


def is_complete(row):
    return bool(row.get("selected_codes")) or row.get("none_correct") == "true"


def validate_annotation(item, data):
    if not isinstance(data, dict):
        raise ValueError("Annotation must be an object.")
    selected = data.get("selected_codes", [])
    none = data.get("none_correct", False)
    if not isinstance(selected, list) or not all(isinstance(c, str) for c in selected):
        raise ValueError("selected_codes must be a list of codes.")
    if not isinstance(none, bool):
        raise ValueError("none_correct must be a boolean.")
    order = [c["code"] for c in item["candidates"]]
    if len(set(selected)) != len(selected) or any(c not in order for c in selected):
        raise ValueError("Selected codes do not match the displayed candidates.")
    if none and selected:
        raise ValueError("Cannot select candidates and 'none' together.")
    row = empty_row(item)
    row["selected_codes"] = ";".join(c for c in order if c in selected)
    row["none_correct"] = "true" if none else "false"
    if is_complete(row):
        row["reviewed_at"] = datetime.now(SGT).isoformat(timespec="seconds")
    return row


class Store:
    def __init__(self, items, path):
        self.items = items
        self.by_id = {i["item_id"]: i for i in items}
        self.path = Path(path)
        self.lock = threading.Lock()
        self.rows = {i["item_id"]: empty_row(i) for i in items}
        if self.path.exists():
            with open(self.path, encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != FIELDS:
                    raise ValueError(f"Unexpected annotation columns in {self.path}")
                seen = set()
                for row in reader:
                    item = self.by_id.get(row["item_id"])
                    if item is None or row["item_id"] in seen:
                        raise ValueError("Saved annotations do not match this review set.")
                    expected = empty_row(item)
                    for key in ("raw_diagnosis", "admission_count", "display_order"):
                        if row[key] != expected[key]:
                            raise ValueError(
                                f"Saved annotations differ from current review data ({row['item_id']}, {key}). "
                                "Use a different --annotations path."
                            )
                    if row["none_correct"] not in ("true", "false"):
                        raise ValueError("Invalid none_correct value in saved annotations.")
                    validate_annotation(item, {
                        "selected_codes": row["selected_codes"].split(";") if row["selected_codes"] else [],
                        "none_correct": row["none_correct"] == "true",
                    })
                    seen.add(row["item_id"])
                    self.rows[row["item_id"]] = row

    def csv_text(self):
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.rows[i["item_id"]] for i in self.items)
        return out.getvalue()

    def save(self, updates):
        with self.lock:
            new_rows = dict(self.rows)
            for item_id, data in updates:
                if item_id not in self.by_id:
                    raise ValueError("Unknown item_id.")
                new_rows[item_id] = validate_annotation(self.by_id[item_id], data)
            previous = self.rows
            self.rows = new_rows
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".review-", suffix=".tmp", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                    f.write(self.csv_text())
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(tmp, 0o644)
                os.replace(tmp, self.path)
            except Exception:
                self.rows = previous
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
            return {item_id: dict(self.rows[item_id]) for item_id, _ in updates}


def render_html(items, mode="standalone", initial=None, delta=False, no_diagnosis=None):
    template = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(
        json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    payload = {
        "items": items,
        "mode": mode,
        "fields": FIELDS,
        "storageKey": ("icd9-mapper-review-delta-" if delta else "icd9-mapper-review-") + fingerprint,
        "initial": initial or {},
        "exportFilename": "llm_review_delta_annotations.csv" if delta else "human_review_annotations.csv",
        "delta": delta,
        "noDiagnosis": no_diagnosis or [],
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return template.replace("__REVIEW_DATA__", encoded)


def make_server(store, host="127.0.0.1", port=8765):
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Review server only binds to localhost.")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, status, body, content_type="application/json; charset=utf-8", extra=None):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host") not in hosts:
                self.send(403, json.dumps({"error": "Forbidden host"}))
                return False
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://{h}" for h in hosts}:
                self.send(403, json.dumps({"error": "Forbidden origin"}))
                return False
            return True

        def do_GET(self):
            if not self.allowed():
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                with store.lock:
                    initial = {k: dict(v) for k, v in store.rows.items()}
                self.send(200, render_html(
                    store.items, "server", initial,
                    delta=getattr(store, "delta", False),
                    no_diagnosis=getattr(store, "no_diagnosis", []),
                ), "text/html; charset=utf-8")
            elif path == "/api/state":
                with store.lock:
                    data = json.dumps(store.rows, ensure_ascii=False)
                self.send(200, data)
            elif path == "/export":
                with store.lock:
                    data = "\ufeff" + store.csv_text()
                self.send(200, data, "text/csv; charset=utf-8", {
                    "Content-Disposition": 'attachment; filename="' + (
                        "llm_review_delta_annotations.csv" if getattr(store, "delta", False)
                        else "human_review_annotations.csv"
                    ) + '"'
                })
            else:
                self.send(404, json.dumps({"error": "Not found"}))

        def do_POST(self):
            if not self.allowed():
                return
            if self.path != "/api/save":
                self.send(404, json.dumps({"error": "Not found"}))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("Invalid request size.")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected application/json.")
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                updates = data["updates"]
                if not isinstance(updates, list):
                    raise ValueError("Invalid updates.")
                saved = store.save([(u["item_id"], u) for u in updates])
                self.send(200, json.dumps({"saved": saved}, ensure_ascii=False))
            except (ValueError, KeyError, TypeError) as exc:
                self.send(400, json.dumps({"error": str(exc)}, ensure_ascii=False))
            except OSError as exc:
                self.send(500, json.dumps({"error": str(exc)}, ensure_ascii=False))

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--standalone", type=Path, help="Write a standalone HTML review page and exit")
    parser.add_argument("--only-changed", type=Path, nargs="?", const=DEFAULT_PREDICTIONS,
                        metavar="BEFORE_PREDICTIONS",
                        help="Review only items whose candidates changed from the given earlier predictions")
    parser.add_argument("--diff-output", type=Path, help="Save the comparison as JSON (with --only-changed)")
    parser.add_argument("--items", nargs="+", metavar="ITEM_ID",
                        help="Review only these original item IDs, preserving their IDs")
    args = parser.parse_args()
    items = build_items(args.predictions)
    delta = args.only_changed is not None or args.items is not None
    no_diagnosis = []
    if args.only_changed is not None:
        diff = compare_predictions(args.only_changed, args.predictions)
        if args.diff_output:
            args.diff_output.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        items = select_delta_items(items, diff)
        no_diagnosis = [
            {"item_id": c["item_id"], "raw_diagnosis": c["raw_diagnosis"]}
            for c in diff["changed_items"] if c["change"] == "no diagnosis found"
        ]
    elif args.diff_output:
        parser.error("--diff-output requires --only-changed")
    if args.items is not None:
        wanted = set(args.items)
        known = {i["item_id"] for i in build_items(args.predictions)}
        unknown = wanted - known
        if unknown:
            parser.error("Unknown item IDs: " + ", ".join(sorted(unknown)))
        items = [i for i in items if i["item_id"] in wanted and i["candidates"]]
    if args.annotations is None:
        args.annotations = ROOT / "results/llm_review_delta_annotations.csv" if delta else DEFAULT_ANNOTATIONS
    if args.annotations.resolve() == (ROOT / "results/llm_review_annotations.csv").resolve():
        parser.error("results/llm_review_annotations.csv is preserved; use a different --annotations path.")
    if args.standalone:
        args.standalone.write_text(
            render_html(items, delta=delta, no_diagnosis=no_diagnosis), encoding="utf-8"
        )
        print(f"Wrote {len(items)} review items to {args.standalone}")
        return
    store = Store(items, args.annotations)
    store.delta = delta
    store.no_diagnosis = no_diagnosis
    server = make_server(store, port=args.port)
    print(f"Review page: http://127.0.0.1:{server.server_address[1]}/", flush=True)
    print(f"{len(items)} unique diagnoses. Saving to {args.annotations}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
