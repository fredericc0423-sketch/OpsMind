from abc import ABC, abstractmethod


class MonitoringAdapter(ABC):

    @abstractmethod
    def get_metrics(self, service_name: str) -> dict | None:
        pass