import math

from statistics import mean, pstdev


# 1. 计算 Z-score

def z_score(value, history):

    if len(history) < 6:
        return None

    mu = mean(history)

    sigma = pstdev(history)

    if sigma == 0:
        return None

    return (value - mu) / sigma


# 2. 计算 EWMA 序列

def ewma(values, alpha=0.2, initial=None):

    if not 0 < alpha <= 1:
        raise ValueError("alpha 必须位于 (0, 1]")

    if not values:
        return []

    if initial is None:

        previous = values[0]
        results = [previous]
        remaining = values[1:]

    else:

        previous = initial
        results = []
        remaining = values

    for value in remaining:

        current = (
            alpha * value
            + (1 - alpha) * previous
        )

        results.append(current)

        previous = current

    return results


# 3. 检测监控指标异常

def detect_anomaly(
    history,
    recent,
    alpha=0.2,
    threshold=3.0,
    direction="high"
):

    if not 0 < alpha <= 1:
        raise ValueError("alpha 不合法")

    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold 不合法")

    if direction not in {"high", "low", "both"}:
        raise ValueError("direction 不合法")

    # 数据不足时不做判断

    if len(history) < 6 or not recent:
        return None

    if not all(
        math.isfinite(x)
        for x in history + recent
    ):
        return None

    mu = mean(history)

    sigma = pstdev(history)

    if sigma == 0:
        return None

    # Z-score 单点检测

    current_value = recent[-1]

    z = z_score(
        current_value,
        history
    )

    # EWMA 持续性偏移检测

    smoothed = ewma(
        recent,
        alpha=alpha,
        initial=mu
    )

    current_ewma = smoothed[-1]

    ewma_sigma = sigma * math.sqrt(
        alpha / (2 - alpha)
    )

    upper = mu + threshold * ewma_sigma

    lower = mu - threshold * ewma_sigma

    if direction == "high":

        point_anomaly = z >= threshold

        ewma_anomaly = current_ewma >= upper

    elif direction == "low":

        point_anomaly = z <= -threshold

        ewma_anomaly = current_ewma <= lower

    else:

        point_anomaly = abs(z) >= threshold

        ewma_anomaly = (
            current_ewma >= upper
            or current_ewma <= lower
        )

    return {
        "current_value": current_value,
        "baseline_mean": mu,
        "baseline_std": sigma,
        "z_score": z,
        "ewma": current_ewma,
        "ewma_upper": upper,
        "ewma_lower": lower,
        "point_anomaly": point_anomaly,
        "ewma_anomaly": ewma_anomaly,
        "is_anomaly": (
            point_anomaly or ewma_anomaly
        )
    }