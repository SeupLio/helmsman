"""自进化闭环测试（G-H5 硬门槛）。

- 显著提升 + 无回归 → 通过
- 提升不显著 → 拒绝
- 回归超过容差 → 拒绝
- 拆分固定且互不重叠
- 保留集读取次数受限且每次记日志
- 灰度：注入更差版本能自动回滚
"""
from __future__ import annotations

import pathlib
import random

from helmsman.evolve.gate import promote_gate, regression_set
from helmsman.evolve.rollout import CanaryController
from helmsman.evolve.splits import HoldoutViolation, ReleaseRunner, split_ids


def _outcomes(n: int, p: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [1.0 if rng.random() < p else 0.0 for _ in range(n)]


def test_gate_promotes_significant_improvement_without_regression() -> None:
    control = _outcomes(200, 0.50, 1)
    treatment = _outcomes(200, 0.66, 2)
    # 让“提升”在配对意义下也成立：treatment 在 control 失败处大多成功
    treatment = [1.0 if c == 0.0 else t for c, t in zip(control, treatment)]
    reg_c = [1.0] * 57 + [0.0] * 3
    reg_t = [1.0] * 58 + [0.0] * 2      # 回归集略有提升，无退化
    d = promote_gate(treatment, control, reg_t, reg_c, tolerance=0.01)
    assert d.promote, d.reason
    assert d.validation is not None


def test_gate_rejects_insignificant_improvement() -> None:
    control = _outcomes(200, 0.60, 5)
    treatment = list(control)
    treatment[0] = 1.0
    d = promote_gate(treatment, control, tolerance=0.05)
    assert not d.promote
    assert "不显著" in d.reason or "未超过" in d.reason


def test_gate_rejects_regression_beyond_tolerance() -> None:
    control = _outcomes(200, 0.5, 7)
    treatment = _outcomes(200, 0.75, 8)
    treatment = [1.0 if c == 0.0 else t for c, t in zip(control, treatment)]
    reg_c = [1.0] * 50
    reg_t = [1.0] * 45 + [0.0] * 5      # 退化 10pp > 1pp
    d = promote_gate(treatment, control, reg_t, reg_c, tolerance=0.01)
    assert not d.promote
    assert "回归集退化" in d.reason


def test_regression_set_keeps_stable_tasks() -> None:
    runs = {"a": [True, True, True], "b": [True, False, True], "c": [False, False, True]}
    assert regression_set(runs, min_success_rate=0.8) == ["a"]


def test_split_is_deterministic_and_disjoint() -> None:
    ids = [f"task_{i}" for i in range(200)]
    s1 = split_ids(ids)
    s2 = split_ids(ids)
    assert s1.to_dict() == s2.to_dict()
    s1.assert_disjoint()
    assert len(s1.train) + len(s1.val) + len(s1.holdout) == 200


def test_holdout_access_is_logged_and_bounded(tmp_path: pathlib.Path) -> None:
    holdout = tmp_path / "holdout.jsonl"
    holdout.write_text('{"id": "h1"}\n{"id": "h2"}\n', encoding="utf-8")
    log = tmp_path / "holdout_access.jsonl"
    runner = ReleaseRunner(holdout, log, max_reads=1)
    rows = runner.load_holdout("最终发布评测", ["v0", "v1"])
    assert len(rows) == 2
    assert runner.log.count == 1
    try:
        runner.load_holdout("再读一次", ["v1"])
        raise AssertionError("第二次读取应被拒绝")
    except HoldoutViolation:
        pass
    assert runner.log.count == 1


def test_canary_rolls_back_worse_candidate() -> None:
    c = CanaryController(ratio=0.5, min_samples=20, max_success_drop=0.05)
    for i in range(30):
        c.observe("v_old", success=True, cost=0.01)
        c.observe("v_new", success=(i % 3 == 0), cost=0.02)
    assert c.state.rolled_back
    assert c.ratio == 0.0
    assert any(h["event"] == "rollback" for h in c.state.history)


def test_canary_promotes_better_candidate() -> None:
    c = CanaryController(ratio=0.5, min_samples=20)
    for i in range(30):
        c.observe("v_old", success=(i % 2 == 0), cost=0.01)
        c.observe("v_new", success=True, cost=0.011)
    assert c.maybe_promote()
    assert c.ratio == 1.0
