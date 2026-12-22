"""Export a detection result as a self-contained HTML report (open in a browser, print to PDF)."""
from __future__ import annotations

import json
from datetime import datetime

from . import ui

_PAGE_CSS = """
<style>
html, body { margin: 0; background: #07090f; color: #e7e9f0;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
body {
  background:
    radial-gradient(1100px 560px at 8% -12%, rgba(139,92,246,0.20), transparent 60%),
    radial-gradient(900px 520px at 100% -5%, rgba(34,211,238,0.11), transparent 60%), #07090f;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
.rp-wrap { max-width: 880px; margin: 0 auto; padding: 40px 24px 60px; }
.rp-top { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
.rp-meta { color: #8b91a5; font-size: .8rem; text-align: right; line-height: 1.6; }
.rp-h { font-size: .74rem; font-weight: 650; letter-spacing: .12em; text-transform: uppercase;
  color: #8b91a5; margin: 34px 0 12px; }
.rp-table { width: 100%; border-collapse: collapse; font-size: .86rem; }
.rp-table th { text-align: left; color: #8b91a5; font-weight: 600; font-size: .72rem; letter-spacing: .08em;
  text-transform: uppercase; padding: 8px 10px; border-bottom: 1px solid rgba(255,255,255,0.1); }
.rp-table td { padding: 10px; border-bottom: 1px solid rgba(255,255,255,0.06); vertical-align: top; color: #cbd5e1; }
.rp-foot { margin-top: 40px; color: #5d6377; font-size: .74rem; text-align: center; line-height: 1.6; }
@media print { .rp-wrap { padding-top: 10px; } .vl-result, .vl-card { break-inside: avoid; } }
</style>"""


def _sentence_table(res: dict) -> str:
    head = "".join(f"<th>S{j + 1}</th>" for j in range(len(res["samples"])))
    rows = []
    for i, s in enumerate(res["sentences"], 1):
        cells = "".join(f"<td>{ui.pill(label)}</td>" for label in s["labels"])
        rows.append(f"<tr><td><b style='color:#fff'>{i}.</b> {ui.esc(s['text'])}</td>"
                    f"<td class='vl-mono' style='color:{ui.score_color(s['score'])}'>{s['score'] * 100:.0f}%</td>{cells}</tr>")
    return (f"<table class='rp-table'><tr><th>Sentence</th><th>Support</th>{head}</tr>"
            f"{''.join(rows)}</table>")


def to_html(res: dict) -> str:
    cfg = res.get("config", {})
    created = res.get("created") or datetime.now().isoformat(timespec="seconds")
    usage = res.get("usage", {})
    meta = (f"Generated {ui.esc(created.replace('T', ' '))}<br>"
            f"Generator <b>{ui.esc(cfg.get('generator', '?'))}</b> · Judge <b>{ui.esc(cfg.get('judge', '?'))}</b><br>"
            f"{cfg.get('n_samples', len(res['samples']))} samples · {usage.get('calls', '?')} LLM calls · "
            f"{res.get('elapsed', 0):.1f}s")
    body = f"""
<div class="rp-wrap">
  <div class="rp-top">{ui.nav_brand(True)}<div class="rp-meta">{meta}</div></div>
  {ui.result_card(res)}
  <div class="rp-h">How the decision was made</div>
  {ui.signals_card(res)}
  <div class="rp-h">Sentence-level consistency</div>
  <div class="vl-card">{_sentence_table(res)}</div>
  <div class="rp-h">Re-generated answers</div>
  {ui.samples_grid(res)}
  <div class="rp-h">Self-verification</div>
  {ui.cove_card(res)}
  <div class="rp-foot">VeriLens · AI-Driven Uncertainty Calibration for Hallucination Detection and
  Self-Verification in Large Language Models.<br>Confidence is an estimate from the model's own consistency;
  it is not a guarantee of factual correctness.</div>
</div>"""
    title = f"VeriLens report · {res['question'][:60]}"
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{ui.esc(title)}</title>{ui.CSS}{_PAGE_CSS}</head><body>{body}</body></html>")


def to_json(res: dict) -> str:
    return json.dumps(res, indent=2, ensure_ascii=False)


def filename(res: dict, ext: str) -> str:
    stem = "".join(c if c.isalnum() else "-" for c in res["question"].lower())[:40].strip("-")
    return f"verilens-{stem or 'report'}.{ext}"
