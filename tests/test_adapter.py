from app.adapters.base import MonitoringAdapter

from app.adapters.mock import MockAdapter

from app.adapters.factory import (
    create_monitoring_adapter
)


def test_mock_adapter_inheritance():

    adapter = MockAdapter()

    assert isinstance(
        adapter,
        MonitoringAdapter
    )


def test_mock_recovered():

    adapter = MockAdapter("recovered")

    metrics = adapter.get_metrics(
        "order-service"
    )

    assert metrics["cpu_usage"] == 45.0


def test_mock_not_recovered():

    adapter = MockAdapter("not_recovered")

    metrics = adapter.get_metrics(
        "order-service"
    )

    assert metrics["cpu_usage"] == 93.5


def test_mock_unavailable():

    adapter = MockAdapter("unavailable")

    metrics = adapter.get_metrics(
        "order-service"
    )

    assert metrics is None


def test_unknown_service():

    adapter = MockAdapter()

    metrics = adapter.get_metrics(
        "unknown-service"
    )

    assert metrics is None


def test_factory():

    adapter = create_monitoring_adapter(
        scenario="recovered"
    )

    assert isinstance(
        adapter,
        MockAdapter
    )