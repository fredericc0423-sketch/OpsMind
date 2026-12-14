import os

from app.adapters.mock import MockAdapter


def create_monitoring_adapter(scenario=None):

    backend = os.getenv(
        "OPSMIND_MONITORING_BACKEND",
        "mock"
    )

    if backend == "mock":

        return MockAdapter(
            scenario=scenario or "recovered"
        )

    raise ValueError(
        f"Unsupported monitoring backend: {backend}"
    )