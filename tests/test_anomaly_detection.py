"""Check the statistical preprocessing used in experiment F."""
import pytest
from app.anomaly_detection import detect_anomaly, ewma, z_score


def test_z_score_and_zero_variance():
    assert z_score(4, [0, 2, 0, 2, 0, 2]) == pytest.approx(3)
    assert z_score(4, [2] * 6) is None


def test_ewma():
    assert ewma([10, 10], alpha=0.2, initial=0) == pytest.approx([2, 3.6])


def test_detect_high_and_low():
    history = [0, 2, 0, 2, 0, 2]
    assert detect_anomaly(history, [5], direction="high")["is_anomaly"]
    assert detect_anomaly(history, [-3], direction="low")["is_anomaly"]
    assert not detect_anomaly(history, [1], direction="high")["is_anomaly"]


def test_insufficient_data():
    assert detect_anomaly([1, 2], [9]) is None
