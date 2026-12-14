import math

from app.adapters.factory import (
    create_monitoring_adapter
)

# 1. 定义恢复阈值
THRESHOLDS = {
    "cpu_usage": 80.0,
    "error_rate": 1.0,
    "latency_ms": 500.0
}


# 2. 获取处置后的模拟指标（统一使用监控适配器）
def verify_after_action(
    service_name: str,
    scenario: str = "recovered",
    adapter=None
):

    if adapter is None:

        adapter = create_monitoring_adapter(
            scenario=scenario
        )

    metrics = adapter.get_metrics(service_name)

    result = evaluate_metrics(metrics)

    return {
        "service_name": service_name,

        "source": type(adapter).__name__,
        "scenario": scenario,

        "metrics": metrics,

        "thresholds": THRESHOLDS.copy(),

        **result
    }


# 3. 判断监控指标是否合法
def valid_metric(value):

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


# 4. 判断故障是否恢复
def evaluate_metrics(metrics):

    if not isinstance(metrics, dict):

        return {
            "status": "unknown",
            "checks": {},
            "reason": "监控数据不可用"
        }

    checks = {}

    for name, threshold in THRESHOLDS.items():

        value = metrics.get(name)

        if not valid_metric(value):

            return {
                "status": "unknown",
                "checks": checks,
                "reason": f"{name} 缺少有效数据"
            }

        if name in ("cpu_usage", "error_rate"):

            if value > 100:

                return {
                    "status": "unknown",
                    "checks": checks,
                    "reason": f"{name} 超出有效范围"
                }

        checks[name] = value <= threshold

    recovered = all(checks.values())

    return {
        "status": (
            "recovered"
            if recovered
            else "not_recovered"
        ),
        "checks": checks,
        "reason": (
            "所有监控指标符合恢复标准"
            if recovered
            else "至少一个监控指标仍然异常"
        )
    }
