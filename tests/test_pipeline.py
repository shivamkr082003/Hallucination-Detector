import pytest

from core.calibration import LogisticCalibrator
from core.llm import _retry_after, parse_json, pick_model
from core.pipeline import DetectionConfig, classify, clean_text, run_detection, split_sentences
from tests.fake_llm import guessed_fact, known_fact

CFG = DetectionConfig(generator="gen", judge="judge", n_samples=3)


# ---------------------------------------------------------------- text utils
def test_split_sentences_keeps_initials_and_abbreviations_together():
    text = "It was written by R. K. Narayan. Dr. Rao reviewed it in 1958. It won an award."
    assert split_sentences(text) == [
        "It was written by R. K. Narayan.", "Dr. Rao reviewed it in 1958.", "It won an award."]


def test_split_sentences_caps_length():
    text = " ".join(f"Sentence {i}." for i in range(12))
    out = split_sentences(text, max_sentences=4)
    assert len(out) == 4 and out[-1].endswith("Sentence 11.")


def test_clean_text_strips_markdown():
    assert clean_text("**Bold** answer\n- item one\n- item two") == "Bold answer item one item two"


def test_classify_bands_and_abstain():
    assert classify(0.9, "supported", 1.0, CFG) == "reliable"
    assert classify(0.6, "partial", 0.5, CFG) == "uncertain"
    assert classify(0.2, "contradicted", 0.1, CFG) == "hallucination"
    assert classify(0.5, "abstained", 0.9, CFG) == "abstained"


# --------------------------------------------------------------- llm helpers
def test_parse_json_handles_wrapped_and_bad_output():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    assert parse_json("not json") is None
    assert parse_json("[1, 2]") is None


def test_retry_after_parses_groq_message():
    assert _retry_after(Exception("Please try again in 2.5s."), 5) == pytest.approx(3.0)
    assert _retry_after(Exception("try again in 1m10s"), 5) == pytest.approx(45.5)  # capped
    assert _retry_after(Exception("no hint"), 4) == pytest.approx(4.5)


def test_pick_model_prefers_listed_order():
    assert pick_model(["a", "b", "c"], ["x", "b", "a"]) == "b"
    assert pick_model(["a"], ["x"]) == "a"
    assert pick_model([], ["x"]) == "x"


# ---------------------------------------------------------------- end to end
def test_known_fact_is_reliable():
    llm = known_fact()
    res = run_detection(llm, "What is the capital of Australia?", CFG)
    assert res["status"] == "reliable"
    assert res["features"]["consistency"] == 1.0
    assert res["verification"]["verdict"] == "supported"
    assert len(res["samples"]) == 3
    assert all(s["labels"] == ["supported"] * 3 for s in res["sentences"])
    # 1 answer + 3 samples + plan + 3 consistency + CoVe answers + CoVe judge
    assert res["usage"]["calls"] == 10


def test_guessed_fact_is_flagged_despite_high_claimed_confidence():
    llm = guessed_fact()
    res = run_detection(llm, "Who wrote Raag Darbari?", CFG)
    assert res["features"]["verbalized"] == 0.95
    assert res["status"] == "hallucination"
    assert res["final"] < 0.45
    assert res["verification"]["issues"]


def test_calibrator_is_used_when_given():
    cal = LogisticCalibrator(weights=[4.0, 1.0, 1.0], bias=-3.0)
    res = run_detection(known_fact(), "What is the capital of Australia?", CFG, calibrator=cal)
    assert res["calibrated"] is not None
    assert res["final"] == res["calibrated"]
    assert res["config"]["calibrator"] is True


def test_progress_callback_reports_every_stage():
    stages = []
    run_detection(known_fact(), "q?", CFG, progress=lambda stage, msg: stages.append(stage))
    assert stages == ["answer", "sample", "check", "verify", "calibrate"]
