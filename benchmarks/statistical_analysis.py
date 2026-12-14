import math
import random

from bisect import bisect_right
from itertools import product
from statistics import mean


# 1. ECDF 经验累积分布函数

class ECDF:

    def __init__(self, samples):

        if len(samples) == 0:
            raise ValueError("样本不能为空")

        self.samples = sorted(samples)
        self.n = len(samples)

    def cdf(self, x):

        count = bisect_right(
            self.samples, x
        )

        return count / self.n

    def quantile(self, p):

        if not 0 < p <= 1:
            raise ValueError("p 必须位于 (0, 1]")

        rank = math.ceil(p * self.n)

        return self.samples[rank - 1]


# 2. Bootstrap 使用的分位数函数

def percentile(values, p):

    ordered = sorted(values)

    position = (len(ordered) - 1) * p

    lower = math.floor(position)
    upper = math.ceil(position)

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


# 3. 检查配对数据

def paired_differences(baseline, improved):

    if len(baseline) != len(improved):
        raise ValueError("两组数据长度必须相同")

    if len(baseline) < 2:
        raise ValueError("至少需要两组配对数据")

    return [
        b - a
        for a, b in zip(baseline, improved)
    ]


# 4. Paired Bootstrap

def paired_bootstrap(
    baseline,
    improved,
    n_resamples=10000,
    confidence=0.95,
    seed=42
):

    if n_resamples <= 0:
        raise ValueError("采样次数必须大于0")

    if not 0 < confidence < 1:
        raise ValueError("置信水平必须位于 (0, 1)")

    differences = paired_differences(
        baseline, improved
    )

    rng = random.Random(seed)

    n = len(differences)

    bootstrap_means = []

    for _ in range(n_resamples):

        sample = rng.choices(
            differences,
            k=n
        )

        bootstrap_means.append(
            mean(sample)
        )

    alpha = 1 - confidence

    lower = percentile(
        bootstrap_means,
        alpha / 2
    )

    upper = percentile(
        bootstrap_means,
        1 - alpha / 2
    )

    return {
        "mean_difference": mean(differences),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": confidence
    }


# 5. Paired Permutation Test

def paired_permutation_test(
    baseline,
    improved,
    n_permutations=10000,
    seed=42
):

    if n_permutations <= 0:
        raise ValueError("置换次数必须大于0")

    differences = paired_differences(
        baseline, improved
    )

    # 零差值不会影响符号翻转结果
    nonzero = [
        d for d in differences
        if d != 0
    ]

    n = len(differences)

    observed = abs(mean(differences))

    extreme_count = 0

    # 小样本：精确枚举

    if len(nonzero) <= 16:

        combinations = product(
            [-1, 1],
            repeat=len(nonzero)
        )

        total = 2 ** len(nonzero)

        for signs in combinations:

            statistic = abs(
                sum(
                    s * d
                    for s, d in zip(signs, nonzero)
                ) / n
            )

            if (
                statistic >= observed
                or math.isclose(statistic, observed)
            ):
                extreme_count += 1

        return {
            "p_value": extreme_count / total,
            "method": "exact",
            "permutations": total
        }

    # 大样本：蒙特卡洛近似

    rng = random.Random(seed)

    for _ in range(n_permutations):

        statistic = abs(
            sum(
                rng.choice([-1, 1]) * d
                for d in nonzero
            ) / n
        )

        if (
            statistic >= observed
            or math.isclose(statistic, observed)
        ):
            extreme_count += 1

    p_value = (
        extreme_count + 1
    ) / (
        n_permutations + 1
    )

    return {
        "p_value": p_value,
        "method": "monte_carlo",
        "permutations": n_permutations
    }