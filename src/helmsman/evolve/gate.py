"""回归把关：配对 bootstrap 检验提升是否显著，同时要求回归集退化不超过容差。

晋升条件（两条同时满足）：
1. 验证集上 treatment 相对 control 的平均提升显著（95% bootstrap CI 下界 > 0，且 p 值 < alpha）；
2. 回归集（上一版已稳定做对的子集）上退化不超过 1 个百分点。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..eval.stats import PairedResult, paired_bootstrap


@dataclass
class GateDecision:
    promote: bool
    reason: str
    validation: PairedResult | None = None
    regression: PairedResult | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"promote": self.promote, "reason": self.reason,
                "validation": None if self.validation is None else vars(self.validation),
                "regression": None if self.regression is None else vars(self.regression),
                "details": self.details}


def regression_set(control_runs: dict[str, list[bool]], min_success_rate: float = 0.8) -> list[str]:
    """回归集 = 上一版已稳定做对的验证集任务子集（多次运行成功率 >= 阈值）。"""
    out = []
    for tid, runs in control_runs.items():
        if runs and sum(1 for r in runs if r) / len(runs) >= min_success_rate:
            out.append(tid)
    return sorted(out)


def promote_gate(treatment: list[float], control: list[float],
                 regression_treatment: list[float] | None = None,
                 regression_control: list[float] | None = None,
                 alpha: float = 0.05, tolerance: float = 0.01,
                 min_gain: float = 0.0, n_boot: int = 10000, seed: int = 0) -> GateDecision:
    if len(treatment) != len(control):
        return GateDecision(False, f"样本数不一致：{len(treatment)} vs {len(control)}")
    if not treatment:
        return GateDecision(False, "没有样本")
    val = paired_bootstrap(treatment, control, n=n_boot, alpha=alpha, seed=seed)
    details = {"alpha": alpha, "tolerance": tolerance, "min_gain": min_gain}
    if val.diff <= min_gain:
        return GateDecision(False, f"平均提升 {val.diff:+.3f} 未超过最小增益 {min_gain:+.3f}", val, details=details)
    if not val.significant or val.p_value >= alpha:
        return GateDecision(False, f"提升不显著（p={val.p_value:.3f}，95%CI [{val.ci_low:+.3f},{val.ci_high:+.3f}]）",
                            val, details=details)
    if regression_treatment is not None and regression_control is not None:
        if len(regression_treatment) != len(regression_control):
            return GateDecision(False, "回归集样本数不一致", val, details=details)
        reg = paired_bootstrap(regression_treatment, regression_control, n=n_boot, alpha=alpha, seed=seed)
        drop = -reg.diff
        details["regression_drop"] = drop
        if drop > tolerance:
            return GateDecision(False, f"回归集退化 {drop:.3%} 超过容差 {tolerance:.1%}", val, reg, details)
        return GateDecision(True, f"显著提升 {val.diff:+.3f}（p={val.p_value:.3f}）且回归退化 {drop:.3%} 在容差内",
                            val, reg, details)
    return GateDecision(True, f"显著提升 {val.diff:+.3f}（p={val.p_value:.3f}），未提供回归集", val, details=details)


def outcomes_to_floats(rows: list[dict[str, Any]]) -> list[float]:
    return [1.0 if r.get("success") else 0.0 for r in rows]
