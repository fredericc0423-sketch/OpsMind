from app.adapters.base import MonitoringAdapter


MOCK_METRICS = {

    "recovered": {
        "cpu_usage": 45.0,
        "error_rate": 0.3,
        "latency_ms": 180.0
    },

    "not_recovered": {
        "cpu_usage": 93.5,
        "error_rate": 5.2,
        "latency_ms": 1200.0
    },

    "unavailable": None
}


class MockAdapter(MonitoringAdapter):

    def __init__(self, scenario="recovered"):
        self.scenario = scenario

    def get_metrics(self, service_name: str) -> dict | None:

        if service_name != "order-service":
            return None

        metrics = MOCK_METRICS.get(self.scenario)

        if metrics is None:
            return None

        return metrics.copy()