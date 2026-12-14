from app.verification import (
    evaluate_metrics,
    verify_after_action
)


def test_recovered():

    result = verify_after_action(
        "order-service",
        "recovered"
    )

    assert result["status"] == "recovered"

    assert all(result["checks"].values())


def test_not_recovered():

    result = verify_after_action(
        "order-service",
        "not_recovered"
    )

    assert result["status"] == "not_recovered"


def test_unavailable():

    result = verify_after_action(
        "order-service",
        "unavailable"
    )

    assert result["status"] == "unknown"


def test_partial_failure():

    metrics = {
        "cpu_usage": 45.0,
        "error_rate": 0.3,
        "latency_ms": 1500.0
    }

    result = evaluate_metrics(metrics)

    assert result["status"] == "not_recovered"

    assert result["checks"]["cpu_usage"] is True

    assert result["checks"]["latency_ms"] is False


def test_missing_metric():

    metrics = {
        "cpu_usage": 45.0
    }

    result = evaluate_metrics(metrics)

    assert result["status"] == "unknown"


def test_boundary():

    metrics = {
        "cpu_usage": 80.0,
        "error_rate": 1.0,
        "latency_ms": 500.0
    }

    result = evaluate_metrics(metrics)

    assert result["status"] == "recovered"


def test_invalid_metric():

    metrics = {
        "cpu_usage": float("nan"),
        "error_rate": 0.3,
        "latency_ms": 180.0
    }

    result = evaluate_metrics(metrics)

    assert result["status"] == "unknown"