import csv
import json
import math

from statistics import pstdev
from pathlib import Path
from datetime import datetime

from app.anomaly_detection import detect_anomaly


def analyze_snapshot(
    raw_data_path,
    top_k=10,
    view="statistics",
    max_metrics=None
):

    root = Path(raw_data_path)

    metrics_path = root / "metrics.csv"
    alert_path = root / "alert.json"

    if not metrics_path.exists() or not alert_path.exists():
        return {
            "status": "unavailable",
            "anomalies": []
        }

    # 读取监控数据

    with metrics_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    # 读取告警时间范围

    alerts = json.loads(
        alert_path.read_text(encoding="utf-8-sig")
    )

    ranges = [
        alert["time_range"].split("~")
        for alert in alerts["alerts"]
        if alert.get("time_range")
    ]

    if not rows or not ranges:
        return {
            "status": "insufficient_data",
            "anomalies": []
        }

    start = min(
        datetime.fromisoformat(r[0].strip())
        for r in ranges
    )

    end = max(
        datetime.fromisoformat(r[1].strip())
        for r in ranges
    )

    rows.sort(
        key=lambda row: datetime.fromisoformat(row["time"])
    )

    # 划分时间窗口

    history = [
        row for row in rows
        if datetime.fromisoformat(row["time"]) < start
    ]

    recent = [
        row for row in rows
        if start <= datetime.fromisoformat(row["time"]) <= end
    ]

    if len(history) < 6 or not recent:
        return {
            "status": "insufficient_data",
            "anomalies": []
        }

    if view not in {"raw", "statistics"}:
        raise ValueError(f"Unknown view: {view}")

    if max_metrics is not None and max_metrics < 1:
        raise ValueError("max_metrics must be positive")

    anomalies = []
    raw_series = {}
    metric_names = []

    for column in sorted(rows[0]):

        if (
            max_metrics is not None
            and len(metric_names) >= max_metrics
        ):
            break

        if column.endswith((
            "-cpu",
            "-mem",
            "-cpu_cfs",
            "-p95latency",
            "-tcp_retans"
        )):
            direction = "high"

        elif column.endswith("-success_rate"):
            direction = "low"

        else:
            continue

        try:
            historical_values = [
                float(row[column]) for row in history
            ]

            recent_values = [
                float(row[column]) for row in recent
            ]

        except (ValueError, TypeError, KeyError):
            continue

        if not all(
            math.isfinite(x)
            for x in historical_values + recent_values
        ):
            continue

        if pstdev(historical_values) == 0:
            continue

        metric_names.append(column)

        # E组：保留原始时间序列

        if view == "raw":

            raw_series[column] = {
                "history": historical_values,
                "recent": recent_values
            }

            continue

        # F组：统计异常检测

        result = detect_anomaly(
            history=historical_values,
            recent=recent_values,
            alpha=0.2,
            threshold=3.0,
            direction=direction
        )

        if result is None:
            raise RuntimeError(
                f"Anomaly detection failed: {column}"
            )

        if result["is_anomaly"]:
            anomalies.append({
                "metric": column,
                **result
            })

    anomalies.sort(
        key=lambda x: abs(x["z_score"]),
        reverse=True
    )

    common = {
        "status": (
            "success" if metric_names
            else "insufficient_data"
        ),
        "data_source": "cloudopsbench",
        "baseline_verified": False,
        "alert_start": start.isoformat(),
        "alert_end": end.isoformat(),
        "history_samples": len(history),
        "recent_samples": len(recent),
        "evaluated_metrics": len(metric_names),
        "metric_names": metric_names
    }

    if view == "raw":

        return {
            **common,
            "view": "raw",
            "history_times": [
                row["time"] for row in history
            ],
            "recent_times": [
                row["time"] for row in recent
            ],
            "series": raw_series
        }

    return {
        **common,
        "view": "statistics",
        "total_anomalies": len(anomalies),
        "anomalies": anomalies[:top_k]
    }