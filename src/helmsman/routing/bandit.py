"""在线路由：线性 Thompson Sampling（LinTS）。

每个档位（arm）维护 A = λI + Σxxᵀ、b = Σr·x；选择时从后验 N(A⁻¹b, v²A⁻¹) 采样参数，
取 xᵀθ 最大的 arm。奖励定义为 success − λ·cost，因此天然在质量与成本之间权衡。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LinTS:
    n_arms: int
    dim: int
    v: float = 0.5
    lam: float = 1.0
    seed: int = 0
    A: list[np.ndarray] = field(default_factory=list)
    b: list[np.ndarray] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.A = [np.eye(self.dim) * self.lam for _ in range(self.n_arms)]
        self.b = [np.zeros(self.dim) for _ in range(self.n_arms)]
        self.counts = [0] * self.n_arms
        self.rewards = [0.0] * self.n_arms

    def choose(self, x: np.ndarray) -> int:
        best, best_val = 0, -1e18
        for a in range(self.n_arms):
            Ainv = np.linalg.inv(self.A[a])
            mu = Ainv @ self.b[a]
            theta = self._rng.multivariate_normal(mu, (self.v ** 2) * Ainv)
            val = float(x @ theta)
            if val > best_val:
                best, best_val = a, val
        return best

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.counts[arm] += 1
        self.rewards[arm] += reward

    def mean_reward(self, arm: int, x: np.ndarray) -> float:
        return float(x @ (np.linalg.inv(self.A[arm]) @ self.b[arm]))


@dataclass
class SimResult:
    cum_regret: list[float]
    cum_reward: float
    arm_counts: list[int]
    per_request: list[dict[str, Any]]


def simulate(records: list[dict[str, Any]], costs: list[float], lam: float,
             n_requests: int = 2000, seed: int = 0, v: float = 0.5) -> SimResult:
    """records: [{x: list[float], p: [p0, p1]}]，p[i] 为该档位成功概率（来自真实评测记录）。"""
    rng = random.Random(seed)
    dim = len(records[0]["x"]) if records else 1
    lints = LinTS(n_arms=len(costs), dim=dim, v=v, seed=seed)
    cum_regret: list[float] = []
    total_regret = 0.0
    total_reward = 0.0
    per = []
    for step in range(n_requests):
        rec = records[rng.randrange(len(records))]
        x = np.asarray(rec["x"], dtype=np.float64)
        expected = [rec["p"][i] - lam * costs[i] for i in range(len(costs))]
        oracle = max(expected)
        arm = lints.choose(x)
        success = 1.0 if rng.random() < rec["p"][arm] else 0.0
        reward = success - lam * costs[arm]
        lints.update(arm, x, reward)
        total_regret += max(0.0, oracle - expected[arm])
        total_reward += reward
        cum_regret.append(total_regret)
        per.append({"step": step, "arm": arm, "success": success, "reward": reward, "x": rec["x"]})
    return SimResult(cum_regret=cum_regret, cum_reward=total_reward,
                     arm_counts=list(lints.counts), per_request=per)


def simulate_fixed_threshold(records: list[dict[str, Any]], costs: list[float], lam: float,
                             threshold: float, n_requests: int = 2000, seed: int = 0) -> SimResult:
    """固定阈值基线：按 p_small ≥ threshold 选 0 档，否则选 1 档。"""
    rng = random.Random(seed)
    total_regret = 0.0
    cum: list[float] = []
    reward_sum = 0.0
    counts = [0] * len(costs)
    per = []
    for step in range(n_requests):
        rec = records[rng.randrange(len(records))]
        expected = [rec["p"][i] - lam * costs[i] for i in range(len(costs))]
        oracle = max(expected)
        arm = 0 if rec["p"][0] >= threshold else 1
        success = 1.0 if rng.random() < rec["p"][arm] else 0.0
        reward = success - lam * costs[arm]
        counts[arm] += 1
        reward_sum += reward
        total_regret += max(0.0, oracle - expected[arm])
        cum.append(total_regret)
        per.append({"step": step, "arm": arm, "success": success, "reward": reward})
    return SimResult(cum_regret=cum, cum_reward=reward_sum, arm_counts=counts, per_request=per)
