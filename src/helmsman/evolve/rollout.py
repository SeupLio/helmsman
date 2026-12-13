"""灰度发布与自动回滚：按流量比例分配新旧版本，指标显著劣化时自动回滚。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class VariantStats:
    name: str
    n: int = 0
    success: int = 0
    errors: int = 0
    cost: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.success / self.n if self.n else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.n if self.n else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "n": self.n, "success_rate": round(self.success_rate, 4),
                "error_rate": round(self.error_rate, 4), "cost": round(self.cost, 6)}


@dataclass
class RolloutState:
    baseline: VariantStats
    candidate: VariantStats
    rolled_back: bool = False
    promoted: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


class CanaryController:
    def __init__(self, baseline: str = "v_old", candidate: str = "v_new", ratio: float = 0.1,
                 min_samples: int = 30, max_success_drop: float = 0.05, max_error_rate: float = 0.15,
                 max_cost_growth: float = 0.5) -> None:
        self.baseline_name = baseline
        self.candidate_name = candidate
        self.ratio = ratio
        self.min_samples = min_samples
        self.max_success_drop = max_success_drop
        self.max_error_rate = max_error_rate
        self.max_cost_growth = max_cost_growth
        self.state = RolloutState(baseline=VariantStats(baseline), candidate=VariantStats(candidate))

    def route(self, request_id: str) -> str:
        h = int.from_bytes(hashlib.blake2b(request_id.encode(), digest_size=4).digest(), "big")
        return self.candidate_name if (h % 1000) < self.ratio * 1000 else self.baseline_name

    def observe(self, variant: str, success: bool, cost: float = 0.0, error: bool = False) -> None:
        stats = self.state.candidate if variant == self.candidate_name else self.state.baseline
        stats.n += 1
        stats.success += 1 if success else 0
        stats.errors += 1 if error else 0
        stats.cost += cost
        self._maybe_rollback()

    def _maybe_rollback(self) -> None:
        b, c = self.state.baseline, self.state.candidate
        if self.state.rolled_back or c.n < self.min_samples or b.n < self.min_samples:
            return
        drop = b.success_rate - c.success_rate
        cost_growth = (c.cost / max(c.n, 1)) / max(b.cost / max(b.n, 1), 1e-9) - 1
        reason = None
        if drop > self.max_success_drop:
            reason = f"成功率下降 {drop:.1%} 超过阈值 {self.max_success_drop:.1%}"
        elif c.error_rate > self.max_error_rate:
            reason = f"错误率 {c.error_rate:.1%} 超过阈值 {self.max_error_rate:.1%}"
        elif cost_growth > self.max_cost_growth:
            reason = f"单请求成本上涨 {cost_growth:.1%} 超过阈值 {self.max_cost_growth:.1%}"
        if reason:
            self.state.rolled_back = True
            self.ratio = 0.0
            self.state.history.append({"event": "rollback", "reason": reason,
                                       "baseline": b.to_dict(), "candidate": c.to_dict()})

    def maybe_promote(self, min_samples: int | None = None) -> bool:
        b, c = self.state.baseline, self.state.candidate
        need = min_samples or self.min_samples
        if self.state.rolled_back or c.n < need:
            return False
        if c.success_rate >= b.success_rate and c.error_rate <= self.max_error_rate:
            self.state.promoted = True
            self.ratio = 1.0
            self.state.history.append({"event": "promote",
                                       "baseline": b.to_dict(), "candidate": c.to_dict()})
            return True
        return False
