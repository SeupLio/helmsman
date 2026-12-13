"""评测统计：bootstrap 置信区间、配对 bootstrap 显著性、pass^k。"""
from __future__ import annotations

import random
from dataclasses import dataclass


def bootstrap_ci(values: list[float], n: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    m = len(values)
    stats = []
    for _ in range(n):
        sample = [values[rng.randrange(m)] for _ in range(m)]
        stats.append(sum(sample) / m)
    stats.sort()
    lo = stats[int(alpha / 2 * n)]
    hi = stats[int((1 - alpha / 2) * n) - 1]
    return (lo, hi)


@dataclass
class PairedResult:
    diff: float
    ci_low: float
    ci_high: float
    p_value: float           # 双侧：diff 的 bootstrap 分布跨过 0 的比例
    n: int
    significant: bool


def paired_bootstrap(treatment: list[float], control: list[float], n: int = 10000,
                     alpha: float = 0.05, seed: int = 0) -> PairedResult:
    """配对 bootstrap：同一批任务上两个版本的逐条差值。"""
    assert len(treatment) == len(control), "配对 bootstrap 要求样本一一对应"
    diffs = [t - c for t, c in zip(treatment, control)]
    if not diffs:
        return PairedResult(0.0, 0.0, 0.0, 1.0, 0, False)
    rng = random.Random(seed)
    m = len(diffs)
    means = []
    for _ in range(n):
        s = [diffs[rng.randrange(m)] for _ in range(m)]
        means.append(sum(s) / m)
    means.sort()
    lo = means[int(alpha / 2 * n)]
    hi = means[int((1 - alpha / 2) * n) - 1]
    diff = sum(diffs) / m
    p = sum(1 for x in means if x <= 0) / n if diff > 0 else sum(1 for x in means if x >= 0) / n
    return PairedResult(diff=diff, ci_low=lo, ci_high=hi, p_value=p, n=m,
                        significant=(lo > 0 or hi < 0))


def pass_at_k(runs: list[list[bool]]) -> float:
    """pass^k：每个任务 k 次重复全部成功的比例（τ-bench 口径）。"""
    if not runs:
        return 0.0
    return sum(1 for r in runs if r and all(r)) / len(runs)


def pass_power_k(runs: list[list[bool]]) -> float:
    """pass@k 风格：k 次中至少一次成功的比例。"""
    if not runs:
        return 0.0
    return sum(1 for r in runs if any(r)) / len(runs)


def rate_ci(successes: int, total: int, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    vals = [1.0] * successes + [0.0] * (total - successes)
    return bootstrap_ci(vals, n=n, seed=seed)
