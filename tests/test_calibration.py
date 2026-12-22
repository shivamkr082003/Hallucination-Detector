import numpy as np
import pytest

from core.calibration import LogisticCalibrator, auroc, brier, cross_val_predict, ece, reliability_bins


def test_ece_is_zero_when_confidence_matches_accuracy():
    probs = [0.9] * 10 + [0.1] * 10
    labels = [1] * 9 + [0] + [0] * 9 + [1]
    assert ece(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_ece_measures_overconfidence():
    # Always 95% sure, right only half the time -> gap of 0.45.
    assert ece([0.95] * 10, [1, 0] * 5) == pytest.approx(0.45)


def test_brier():
    assert brier([1, 0], [1, 0]) == 0
    assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)


def test_auroc_perfect_random_and_degenerate():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert auroc([0.3, 0.4], [1, 1]) is None


def test_reliability_bins_cover_all_points():
    rng = np.random.default_rng(0)
    p = rng.random(50)
    bins = reliability_bins(p, (rng.random(50) < p).astype(int))
    assert sum(b["count"] for b in bins) == 50


def test_calibrator_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.random((200, 3))
    y = (X[:, 0] > 0.5).astype(int)  # only consistency matters
    cal = LogisticCalibrator().fit(X, y)
    assert cal.w[0] > abs(cal.w[1]) and cal.w[0] > abs(cal.w[2])
    assert auroc(cal.predict(X), y) > 0.95

    path = tmp_path / "cal.json"
    cal.save(path)
    loaded = LogisticCalibrator.load(path)
    assert np.allclose(loaded.predict(X), cal.predict(X))
    assert 0 <= loaded.predict_one({"consistency": 0.9, "verification": 0.5, "verbalized": 0.9}) <= 1


def test_load_missing_file_returns_none(tmp_path):
    assert LogisticCalibrator.load(tmp_path / "nope.json") is None


def test_cross_val_predict_is_out_of_fold():
    rng = np.random.default_rng(2)
    X = rng.random((40, 3))
    y = (X[:, 0] > 0.5).astype(int)
    oof = cross_val_predict(X, y, k=5)
    assert oof.shape == (40,)
    assert ((oof >= 0) & (oof <= 1)).all()
    assert auroc(oof, y) > 0.8
