"""History, report export and batch mode."""
import json

from core import batch, history, report
from core.pipeline import DetectionConfig, run_detection
from tests.fake_llm import guessed_fact, known_fact

CFG = DetectionConfig(generator="gen", judge="judge", n_samples=2)


def _result():
    return run_detection(guessed_fact(), "Who wrote <Raag Darbari>?", CFG)


# ------------------------------------------------------------------- history
def test_history_add_recent_get_clear(tmp_path):
    path = tmp_path / "history.jsonl"
    first = history.add(_result(), path)
    second = history.add(run_detection(known_fact(), "Capital?", CFG), path)
    assert first["id"] != second["id"] and "created" in first
    assert [e["id"] for e in history.recent(5, path)] == [second["id"], first["id"]]
    assert history.get(first["id"], path)["question"] == "Who wrote <Raag Darbari>?"
    history.clear(path)
    assert history.load(path) == []


def test_history_skips_corrupt_lines_and_caps_size(tmp_path, monkeypatch):
    path = tmp_path / "history.jsonl"
    path.write_text('{"id": "a", "question": "q"}\nnot-json\n')
    assert [e["id"] for e in history.load(path)] == ["a"]
    monkeypatch.setattr(history, "MAX_ENTRIES", 3)
    for i in range(5):
        history.add({"id": f"x{i}", "question": "q"}, path)
    assert [e["id"] for e in history.load(path)] == ["x2", "x3", "x4"]


# -------------------------------------------------------------------- report
def test_html_report_is_standalone_and_escaped():
    res = _result()
    html = report.to_html(res)
    assert html.startswith("<!DOCTYPE html>")
    assert "Likely hallucination" in html
    assert "&lt;Raag Darbari&gt;" in html and "<Raag Darbari>" not in html
    assert "Premchand" in html and "Shrilal Shukla" in html


def test_json_report_round_trips():
    res = _result()
    assert json.loads(report.to_json(res))["answer"] == res["answer"]
    assert report.filename(res, "html") == "verilens-who-wrote--raag-darbari.html"


# --------------------------------------------------------------------- batch
def test_parse_text_and_csv():
    items = batch.parse_text("# comment\nQ1?\n\nQ2? || Ref 2\n")
    assert items == [{"question": "Q1?", "reference": None}, {"question": "Q2?", "reference": "Ref 2"}]
    csv_items = batch.parse_csv(b"\xef\xbb\xbfQuestion,Reference\nQ1?,A1\nQ2?,\n,skip\n")
    assert csv_items == [{"question": "Q1?", "reference": "A1"}, {"question": "Q2?", "reference": None}]
    assert batch.parse_csv("question\nOnly?\n") == [{"question": "Only?", "reference": None}]


def test_run_batch_grades_and_summarises():
    llm = guessed_fact()
    items = [{"question": "Who wrote Raag Darbari?", "reference": "Shrilal Shukla"},
             {"question": "Another?", "reference": None}]
    seen = []
    rows = batch.run_batch(llm, CFG, items, progress=lambda i, n, q: seen.append(i))
    assert seen == [0, 1, 2]
    assert rows[0]["correct"] is False and "correct" not in rows[1]
    s = batch.summary(rows)
    assert s["done"] == 2 and s["graded"] == 1 and s["accuracy"] == 0.0
    assert s["by_status"]["hallucination"] == 2


def test_run_batch_records_errors_without_stopping():
    class Broken:
        def usage(self):
            return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        def chat(self, *a, **k):
            raise RuntimeError("boom")

    rows = batch.run_batch(Broken(), CFG, [{"question": "q", "reference": None}])
    assert rows[0]["status"] == "error" and "boom" in rows[0]["error"]
    assert batch.summary(rows)["errors"] == 1
