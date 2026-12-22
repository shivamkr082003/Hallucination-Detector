"""Batch mode: run the detector on many questions and, when references are given, grade them."""
from __future__ import annotations

import csv
import io
from typing import Callable

from .calibration import LogisticCalibrator, auroc, ece
from .evaluation import grade
from .llm import LLM
from .pipeline import DetectionConfig, run_detection

MAX_QUESTIONS = 25


def parse_text(text: str) -> list[dict]:
    """One question per line. 'question || reference' adds a reference answer."""
    items = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        question, _, reference = line.partition("||")
        items.append({"question": question.strip(), "reference": reference.strip() or None})
    return [i for i in items if i["question"]]


def parse_csv(raw: bytes | str) -> list[dict]:
    """CSV with a 'question' column and an optional 'reference' column (case-insensitive)."""
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []
    cols = {name.strip().lower(): name for name in reader.fieldnames}
    q_col = cols.get("question") or cols.get("questions") or reader.fieldnames[0]
    r_col = cols.get("reference") or cols.get("answer") or cols.get("ground_truth")
    items = []
    for row in reader:
        q = (row.get(q_col) or "").strip()
        if q:
            ref = (row.get(r_col) or "").strip() if r_col else ""
            items.append({"question": q, "reference": ref or None})
    return items


def run_batch(
    llm: LLM,
    cfg: DetectionConfig,
    items: list[dict],
    calibrator: LogisticCalibrator | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict]:
    """Analyse each question in turn. A failure on one question is recorded, not raised."""
    rows = []
    for i, item in enumerate(items):
        if progress:
            progress(i, len(items), item["question"])
        row = {"question": item["question"], "reference": item.get("reference")}
        try:
            res = run_detection(llm, item["question"], cfg, calibrator=calibrator)
            row.update({
                "answer": res["answer"], "status": res["status"], "confidence": res["final"],
                "consistency": res["features"]["consistency"], "verification": res["features"]["verification"],
                "verbalized": res["features"]["verbalized"], "verdict": res["verification"]["verdict"],
                "elapsed": res["elapsed"], "result": res, "error": None,
            })
            if item.get("reference"):
                row["correct"], row["grade_reason"] = grade(llm, cfg.judge, item, res["answer"])
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            row.update({"status": "error", "error": str(exc)[:300]})
        rows.append(row)
    if progress:
        progress(len(items), len(items), "")
    return rows


def summary(rows: list[dict]) -> dict:
    done = [r for r in rows if r.get("status") != "error"]
    graded = [r for r in done if "correct" in r]
    out = {
        "n": len(rows), "done": len(done), "errors": len(rows) - len(done),
        "by_status": {s: sum(1 for r in done if r["status"] == s)
                      for s in ("reliable", "uncertain", "hallucination", "abstained")},
        "mean_confidence": sum(r["confidence"] for r in done) / len(done) if done else None,
        "graded": len(graded), "accuracy": None, "auroc": None, "ece": None,
    }
    if graded:
        y = [1 if r["correct"] else 0 for r in graded]
        p = [r["confidence"] for r in graded]
        out["accuracy"] = sum(y) / len(y)
        out["auroc"] = auroc(p, y)
        out["ece"] = ece(p, y)
    return out
