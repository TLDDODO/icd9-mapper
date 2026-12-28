#!/usr/bin/env python3
"""Generate a standalone blind review HTML page for Step 2 LLM admissions outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/llm_admissions_95_run.json"
DEFAULT_HTML = ROOT / "results/llm_layer_review.html"
DEFAULT_KEY = ROOT / "results/llm_blind_review_key.json"
DEFAULT_SEED = "icd9-llm-blind-review-v1"
NO_CODE_SENTINEL = "NO_SUITABLE_CODE"

HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>入院诊断编码盲审复核</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2430; --muted:#5c6675; --line:#dde2ea; --accent:#1f5eff; --accent-soft:#eef3ff; --warn:#b42318; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--ink); }
  .wrap { max-width:860px; margin:0 auto; padding:20px 16px 40px; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }
  h1 { margin:0; font-size:19px; }
  .progress { font-size:13px; color:var(--muted); }
  .bar { height:6px; background:#e5e9f0; border-radius:999px; overflow:hidden; margin-bottom:16px; }
  .bar > div { height:100%; background:var(--accent); width:0; transition:width .15s; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px; box-shadow:0 1px 3px rgba(16,24,40,.04); }
  .meta { display:flex; justify-content:space-between; align-items:center; font-size:13px; color:var(--muted); margin-bottom:8px; }
  .diag { font-size:21px; font-weight:650; padding:12px 14px; background:#f8fafc; border:1px solid var(--line); border-radius:8px; margin-bottom:16px; word-break:break-word; }
  .options { display:flex; flex-direction:column; gap:10px; }
  .opt { display:flex; align-items:flex-start; gap:10px; padding:12px 14px; border:1.5px solid var(--line); border-radius:10px; cursor:pointer; background:#fff; transition:border-color .12s, background .12s; }
  .opt:hover { border-color:#b8c4d6; }
  .opt.checked { border-color:var(--accent); background:var(--accent-soft); }
  .opt.none.checked { border-color:var(--warn); background:#fef3f2; }
  .opt input { margin-top:3px; width:17px; height:17px; accent-color:var(--accent); flex:0 0 auto; }
  .opt.none input { accent-color:var(--warn); }
  .key { display:inline-block; min-width:22px; text-align:center; font-size:12px; font-weight:600; color:var(--muted); background:#f0f2f6; border:1px solid var(--line); border-radius:5px; padding:1px 5px; margin-right:6px; }
  .code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-weight:650; margin-right:8px; }
  .title { color:var(--ink); }
  .hint { margin-top:14px; font-size:12.5px; color:var(--muted); }
  .nav { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-top:16px; }
  .btn-group { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  button { font:inherit; font-size:13.5px; padding:8px 13px; border-radius:8px; border:1px solid var(--line); background:#fff; color:var(--ink); cursor:pointer; }
  button:hover:not(:disabled) { background:#f3f5f9; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  button.primary:hover:not(:disabled) { background:#184fd6; }
  select { font:inherit; font-size:13.5px; padding:7px 10px; border-radius:8px; border:1px solid var(--line); background:#fff; }
  .status { margin-top:10px; min-height:20px; font-size:13px; color:var(--muted); }
  .status.err { color:var(--warn); }
  .footer-note { margin-top:16px; font-size:12px; color:var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>入院诊断编码盲审复核</h1>
    <div class="progress" id="progress"></div>
  </header>
  <div class="bar"><div id="barFill"></div></div>
  <div class="card">
    <div class="meta">
      <span id="itemMeta"></span>
      <span id="savedBadge"></span>
    </div>
    <div class="diag" id="diagText"></div>
    <div class="options" id="options"></div>
    <div class="hint">
      快捷键：数字键 1–5 勾选/取消候选，0 或 N 勾选“都不对”，Enter / → 下一条，← 上一条。进度自动保存在浏览器本地。
    </div>
  </div>
  <div class="nav">
    <div class="btn-group">
      <button id="prevBtn">← 上一条</button>
      <button id="nextBtn" class="primary">下一条 →</button>
      <button id="nextUnreviewedBtn">跳到下一条未审</button>
      <select id="jumpSelect" aria-label="跳转条目"></select>
    </div>
    <div class="btn-group">
      <button id="exportBtn">导出 CSV</button>
      <button id="importBtn">导入 CSV</button>
      <input type="file" id="importFile" accept=".csv,text/csv" hidden>
    </div>
  </div>
  <div class="status" id="status"></div>
  <div class="footer-note">
    说明：条目顺序与候选顺序均已随机打乱，仅展示原始入院诊断文本及候选编码与名称；可多选，若均不合适请勾选“都不对”。
  </div>
</div>
<script>
const REVIEW_DATA = __REVIEW_DATA__;
const STORAGE_KEY = "icd9_llm_blind_review_v1";
(function () {
  const items = REVIEW_DATA.items || [];
  const byId = new Map(items.map(it => [it.blind_id, it]));
  const $ = id => document.getElementById(id);
  let rows = {};
  let index = 0;

  function loadLocal() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) rows = JSON.parse(raw) || {};
    } catch (_) { rows = {}; }
  }
  function saveLocal() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(rows));
      status("已自动保存到本地浏览器");
    } catch (e) {
      status("本地保存失败：" + e.message, true);
    }
  }
  function status(msg, err) {
    const el = $("status");
    el.textContent = msg || "";
    el.className = "status" + (err ? " err" : "");
  }
  function isReviewed(id) {
    const r = rows[id];
    return !!(r && (r.none_correct || (r.selected_codes && r.selected_codes.length > 0)));
  }
  function currentRow(it) {
    return rows[it.blind_id] || {
      blind_id: it.blind_id,
      raw_diagnosis: it.raw_diagnosis,
      selected_codes: [],
      none_correct: false,
      display_order: it.candidates.map(c => c.code),
      reviewed_at: ""
    };
  }
  function setRow(it, next) {
    next.reviewed_at = new Date().toISOString();
    rows[it.blind_id] = next;
    saveLocal();
    render();
  }
  function toggle(optIdx) {
    const it = items[index];
    if (!it || optIdx < 0 || optIdx >= it.candidates.length) return;
    const code = it.candidates[optIdx].code;
    const row = currentRow(it);
    const set = new Set(row.selected_codes || []);
    if (set.has(code)) set.delete(code); else set.add(code);
    row.selected_codes = Array.from(set);
    if (row.selected_codes.length > 0) row.none_correct = false;
    setRow(it, row);
  }
  function toggleNone() {
    const it = items[index];
    if (!it) return;
    const row = currentRow(it);
    row.none_correct = !row.none_correct;
    if (row.none_correct) row.selected_codes = [];
    setRow(it, row);
  }
  function go(newIdx) {
    if (!items.length) return;
    index = Math.max(0, Math.min(items.length - 1, newIdx));
    render();
  }
  function next() { if (index + 1 < items.length) go(index + 1); }
  function nextUnreviewed() {
    for (let step = 1; step <= items.length; step++) {
      const i = (index + step) % items.length;
      if (!isReviewed(items[i].blind_id)) { go(i); return; }
    }
    status("全部条目均已完成复核！");
  }
  function renderSelect() {
    const sel = $("jumpSelect");
    sel.innerHTML = "";
    items.forEach((it, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      const mark = isReviewed(it.blind_id) ? "✓ " : "○ ";
      opt.textContent = mark + (i + 1) + "/" + items.length + " · " + it.blind_id;
      if (i === index) opt.selected = true;
      sel.appendChild(opt);
    });
  }
  function render() {
    const done = items.filter(it => isReviewed(it.blind_id)).length;
    $("progress").textContent = "已完成 " + done + " / " + items.length;
    $("barFill").style.width = (items.length ? (done / items.length) * 100 : 0) + "%";
    renderSelect();

    const it = items[index];
    if (!it) return;
    const row = currentRow(it);
    $("itemMeta").textContent = "条目 " + (index + 1) + " / " + items.length + " · " + it.blind_id;
    $("savedBadge").textContent = isReviewed(it.blind_id) ? "已复核" : "未复核";
    $("diagText").textContent = it.raw_diagnosis;

    const box = $("options");
    box.innerHTML = "";
    const selectedSet = new Set(row.selected_codes || []);
    it.candidates.forEach((c, i) => {
      const label = document.createElement("label");
      label.className = "opt" + (selectedSet.has(c.code) ? " checked" : "");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = selectedSet.has(c.code);
      cb.addEventListener("change", () => toggle(i));
      const body = document.createElement("div");
      const k = document.createElement("span");
      k.className = "key";
      k.textContent = String(i + 1);
      const codeEl = document.createElement("span");
      codeEl.className = "code";
      codeEl.textContent = c.code;
      const titleEl = document.createElement("span");
      titleEl.className = "title";
      titleEl.textContent = c.title;
      body.append(k, codeEl, titleEl);
      label.append(cb, body);
      box.appendChild(label);
    });

    const noneLabel = document.createElement("label");
    noneLabel.className = "opt none" + (row.none_correct ? " checked" : "");
    const noneCb = document.createElement("input");
    noneCb.type = "checkbox";
    noneCb.checked = !!row.none_correct;
    noneCb.addEventListener("change", toggleNone);
    const noneBody = document.createElement("div");
    const nk = document.createElement("span");
    nk.className = "key";
    nk.textContent = "0";
    const nt = document.createElement("span");
    nt.className = "title";
    nt.textContent = "都不对";
    noneBody.append(nk, nt);
    noneLabel.append(noneCb, noneBody);
    box.appendChild(noneLabel);

    $("prevBtn").disabled = index === 0;
    $("nextBtn").disabled = index === items.length - 1;
  }

  function csvEscape(val) {
    const s = String(val == null ? "" : val);
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function exportCsv() {
    const header = ["blind_id", "raw_diagnosis", "selected_codes", "none_correct", "display_order", "reviewed_at"];
    const lines = [header.join(",")];
    for (const it of items) {
      const r = rows[it.blind_id];
      if (!r) continue;
      lines.push([
        r.blind_id,
        it.raw_diagnosis,
        (r.selected_codes || []).join(";"),
        r.none_correct ? "true" : "false",
        (r.display_order || it.candidates.map(c => c.code)).join(";"),
        r.reviewed_at || ""
      ].map(csvEscape).join(","));
    }
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "llm_blind_review_annotations.csv";
    a.click();
    URL.revokeObjectURL(url);
    status("已导出 CSV（" + (lines.length - 1) + " 条标注）");
  }
  function parseCsv(text) {
    const out = [];
    let row = [], cell = "", inQ = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (inQ) {
        if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') inQ = false;
        else cell += ch;
      } else {
        if (ch === '"') inQ = true;
        else if (ch === ',') { row.push(cell); cell = ""; }
        else if (ch === '\n' || ch === '\r') {
          if (ch === '\r' && text[i + 1] === '\n') i++;
          row.push(cell); out.push(row); row = []; cell = "";
        } else cell += ch;
      }
    }
    if (cell.length || row.length) { row.push(cell); out.push(row); }
    return out;
  }

  $("prevBtn").addEventListener("click", () => go(index - 1));
  $("nextBtn").addEventListener("click", next);
  $("nextUnreviewedBtn").addEventListener("click", nextUnreviewed);
  $("jumpSelect").addEventListener("change", e => go(Number(e.target.value)));
  $("exportBtn").addEventListener("click", exportCsv);
  $("importBtn").addEventListener("click", () => $("importFile").click());
  $("importFile").addEventListener("change", async e => {
    const file = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      const parsed = parseCsv(await file.text());
      if (parsed.length < 2) throw new Error("CSV 为空");
      const header = parsed[0];
      const idxId = header.indexOf("blind_id");
      const idxSel = header.indexOf("selected_codes");
      const idxNone = header.indexOf("none_correct");
      const idxOrder = header.indexOf("display_order");
      const idxAt = header.indexOf("reviewed_at");
      if (idxId < 0 || idxSel < 0 || idxNone < 0) throw new Error("缺少必要列");
      let count = 0;
      for (let i = 1; i < parsed.length; i++) {
        const cols = parsed[i];
        const id = cols[idxId];
        if (!id || !byId.has(id)) continue;
        const it = byId.get(id);
        rows[id] = {
          blind_id: id,
          raw_diagnosis: it.raw_diagnosis,
          selected_codes: cols[idxSel] ? cols[idxSel].split(";").filter(Boolean) : [],
          none_correct: String(cols[idxNone]).toLowerCase() === "true",
          display_order: idxOrder >= 0 && cols[idxOrder] ? cols[idxOrder].split(";").filter(Boolean) : it.candidates.map(c => c.code),
          reviewed_at: idxAt >= 0 ? (cols[idxAt] || "") : ""
        };
        count++;
      }
      saveLocal();
      render();
      status("已导入 " + count + " 条标注");
    } catch (err) {
      status("导入失败：" + err.message, true);
    }
  });

  document.addEventListener("keydown", e => {
    if (!items.length || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    const tag = e.target.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA" || (tag === "INPUT" && e.target.type !== "checkbox")) return;
    if (/^[1-5]$/.test(e.key)) { e.preventDefault(); toggle(Number(e.key) - 1); }
    else if (e.key === "0" || e.key.toLowerCase() === "n") { e.preventDefault(); toggleNone(); }
    else if (e.key === "Enter" || e.key === "ArrowRight") { e.preventDefault(); next(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); go(index - 1); }
  });

  loadLocal();
  render();
})();
</script>
</body>
</html>
"""


def build_blind_review(records: list[dict], seed: str = DEFAULT_SEED) -> tuple[dict, dict]:
    """Build blind review payload (HTML-safe, zero leaks) and separate unblinding key."""
    seed_int = int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed_int)

    order = list(range(len(records)))
    rng.shuffle(order)

    blind_items = []
    key_entries = []
    for display_idx, orig_idx in enumerate(order, 1):
        rec = records[orig_idx]
        blind_id = f"case_{display_idx:03d}"
        selected = rec.get("selected") or []

        if selected:
            cand_pairs = [
                {
                    "code": s["icd9_code"],
                    "title": s["title"],
                    "orig_rank": s.get("rank", i + 1),
                }
                for i, s in enumerate(selected)
            ]
            rng.shuffle(cand_pairs)
            public_candidates = [{"code": c["code"], "title": c["title"]} for c in cand_pairs]
            cand_key = [
                {"display_pos": pos, "code": c["code"], "orig_rank": c["orig_rank"]}
                for pos, c in enumerate(cand_pairs, 1)
            ]
        else:
            public_candidates = [
                {"code": NO_CODE_SENTINEL, "title": "无合适编码 (no suitable code)"}
            ]
            cand_key = [
                {"display_pos": 1, "code": NO_CODE_SENTINEL, "orig_rank": None}
            ]

        blind_items.append({
            "blind_id": blind_id,
            "raw_diagnosis": rec["raw_text"],
            "candidates": public_candidates,
        })
        key_entries.append({
            "blind_id": blind_id,
            "display_index": display_idx,
            "item_id": rec.get("item_id"),
            "orig_index": orig_idx,
            "raw_diagnosis": rec["raw_text"],
            "admission_count": rec.get("admission_count"),
            "status": rec.get("status"),
            "routing": rec.get("routing"),
            "verified": (rec.get("verification") or {}).get("verified"),
            "candidate_order": cand_key,
        })

    html_payload = {"items": blind_items}
    key_payload = {
        "seed": seed,
        "total_items": len(blind_items),
        "entries": key_entries,
    }
    return html_payload, key_payload


def render_blind_review_html(html_payload: dict) -> str:
    safe_json = json.dumps(html_payload, ensure_ascii=False).replace("</", r"<\/")
    return HTML_TEMPLATE.replace("__REVIEW_DATA__", safe_json)


def generate_files(
    run_path: Path = DEFAULT_RUN,
    html_path: Path = DEFAULT_HTML,
    key_path: Path = DEFAULT_KEY,
    seed: str = DEFAULT_SEED,
) -> tuple[Path, Path]:
    with open(run_path, encoding="utf-8") as f:
        records = json.load(f)
    html_payload, key_payload = build_blind_review(records, seed=seed)
    html_text = render_blind_review_html(html_payload)

    html_path.parent.mkdir(parents=True, exist_ok=True)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return html_path, key_path


def main():
    parser = argparse.ArgumentParser(description="Generate standalone blind review HTML for Step 2 LLM run.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    args = parser.parse_args()
    html_path, key_path = generate_files(args.input, args.html, args.key, args.seed)
    print(f"[BlindReview] Wrote HTML to {html_path}")
    print(f"[BlindReview] Wrote key to {key_path}")


if __name__ == "__main__":
    main()
