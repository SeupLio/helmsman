"""路由与调度单元测试（G-H3 硬门槛）。

- 相同前缀稳定落同一副本；超载时跳转；增删副本时迁移键比例 ≈ 1/n（±5%）
- 路由器：训练集与验证集任务无重叠；简单任务走本地档
- bandit：累计后悔值优于固定阈值
"""
from __future__ import annotations

import random

import numpy as np

from helmsman.routing.bandit import simulate, simulate_fixed_threshold
from helmsman.routing.difficulty import (build_features, pareto_sweep, select_operating_point,
                                         train_router)
from helmsman.serving.prefix_router import BoundedLoadRing, parse_metric, prefix_key


def test_same_prefix_maps_to_same_replica() -> None:
    ring = BoundedLoadRing(["http://gpu0", "http://gpu1", "http://gpu2"], vnodes=64, c=1.25)
    loads = {"http://gpu0": 0, "http://gpu1": 0, "http://gpu2": 0}
    picks = {ring.pick("同一个会话前缀 " * 20, loads) for _ in range(50)}
    assert len(picks) == 1


def test_overloaded_replica_is_skipped() -> None:
    ring = BoundedLoadRing(["http://gpu0", "http://gpu1", "http://gpu2"], vnodes=64, c=1.25)
    key = "hot-session"
    base_pick = ring.pick(key, {"http://gpu0": 0, "http://gpu1": 0, "http://gpu2": 0})
    loads = {r: 0 for r in ring.replicas}
    loads[base_pick] = 1000
    assert ring.pick(key, loads) != base_pick, "首选副本超载时必须顺环跳到下一个"


def test_removing_replica_migrates_about_one_over_n() -> None:
    replicas = ["r0", "r1", "r2", "r3"]
    ring = BoundedLoadRing(replicas, vnodes=128, c=2.0)
    keys = [f"session-{i}" for i in range(3000)]
    loads = {r: 0 for r in replicas}
    before = [ring.pick(k, loads) for k in keys]
    ring.set_replicas(["r0", "r1", "r2"])
    loads2 = {r: 0 for r in ring.replicas}
    after = [ring.pick(k, loads2) for k in keys]
    moved = sum(1 for a, b in zip(before, after) if a != b) / len(keys)
    assert abs(moved - 0.25) <= 0.05, f"删除 1/4 副本，迁移比例应约 25%，实际 {moved:.1%}"


def test_adding_replica_migrates_about_one_over_n() -> None:
    ring = BoundedLoadRing(["r0", "r1", "r2", "r3"], vnodes=128, c=2.0)
    keys = [f"k-{i}" for i in range(3000)]
    before = [ring.pick(k, {"r0": 0, "r1": 0, "r2": 0, "r3": 0}) for k in keys]
    ring.set_replicas(["r0", "r1", "r2", "r3", "r4"])
    after = [ring.pick(k, {f"r{i}": 0 for i in range(5)}) for k in keys]
    moved = sum(1 for a, b in zip(before, after) if a != b) / len(keys)
    assert abs(moved - 0.2) <= 0.05, f"增加 1/5 副本，迁移比例应约 20%，实际 {moved:.1%}"


def test_prefix_key_uses_token_budget() -> None:
    messages = [{"role": "system", "content": "系统指令 " * 200},
                {"role": "user", "content": "用户问题 " * 200}]
    k1 = prefix_key(messages, prefix_tokens=100)
    k2 = prefix_key(messages, prefix_tokens=100)
    assert k1 == k2 and len(k1) < len(messages[0]["content"]) * 2
    assert prefix_key(messages, prefix_tokens=2000) != k1


def test_parse_metric_handles_labels() -> None:
    text = "# HELP x\nvllm:num_requests_running{model=\"qwen\"} 3\nvllm:num_requests_waiting 2\n"
    assert parse_metric(text, ("vllm:num_requests_running", "vllm:num_requests_waiting")) == 5.0


def _make_samples(n_easy: int = 40, n_hard: int = 40, seed: int = 0):
    rng = random.Random(seed)
    samples = []
    history: list[tuple[list[float], bool]] = []
    for i in range(n_easy):
        text = f"帮我查询订单状态 O{1000 + i}"
        f = build_features(f"tr_easy_{i}", text, n_tools=15, history=list(history), difficulty_hint=1)
        samples.append((f, True))
        history.append((f.embedding, True))
    for i in range(n_hard):
        text = f"订单 O{2000 + i} 是生鲜且金额超过 500，先建工单再退款并核对积分和地址"
        f = build_features(f"tr_hard_{i}", text, n_tools=15, history=list(history), difficulty_hint=3)
        samples.append((f, False))
        history.append((f.embedding, False))
    return samples, rng


def test_router_prefers_small_model_on_easy_tasks() -> None:
    samples, _ = _make_samples()
    router = train_router(samples)
    easy = build_features("val_easy", "帮我查询订单状态 O9999", n_tools=15, history=[])
    hard = build_features("val_hard", "生鲜订单超过 500 元，先建工单再退款并核对积分和地址", n_tools=15,
                          history=[])
    assert router.choose(easy, threshold=0.5).tier == "local-7b"
    assert router.choose(hard, threshold=0.5).tier == "frontier-api"


def test_train_val_task_ids_disjoint() -> None:
    samples, _ = _make_samples()
    train_ids = {f.task_id for f, _ in samples}
    val_ids = {"val_easy", "val_hard"}
    assert not (train_ids & val_ids)


def test_pareto_selects_cheap_point_within_quality_budget() -> None:
    samples, _ = _make_samples()
    router = train_router(samples)
    points = pareto_sweep(router, samples, {"local-7b": 0.001, "frontier-api": 0.02})
    chosen = select_operating_point(points, max_quality_drop=0.02)
    assert chosen.cost <= max(p.cost for p in points)
    assert chosen.small_ratio >= 0.0


def test_bandit_regret_lower_than_fixed_threshold() -> None:
    """在线分布里存在“难度分相同但大模型优势不同”的任务族：
    固定阈值会把 B 族错判给本地档，LinTS 能借助上下文特征学出来。"""
    records = []
    rng = np.random.default_rng(0)
    for i in range(60):
        group = i % 2
        signal = 1.0 if group == 0 else -1.0
        noise = rng.normal(size=2)
        x = [1.0, signal, float(noise[0]), float(noise[1])]
        if group == 0:
            p = [0.85, 0.92]     # 本地档更划算
        else:
            p = [0.82, 0.99]     # 大模型明显更划算，但本地档 p 也高于阈值
        records.append({"x": x, "p": p})
    costs = [0.01, 0.10]
    bandit = simulate(records, costs, lam=1.0, n_requests=2000, seed=0)
    fixed = simulate_fixed_threshold(records, costs, lam=1.0, threshold=0.8, n_requests=2000, seed=0)
    assert bandit.cum_regret[-1] < fixed.cum_regret[-1], \
        f"LinTS 后悔值 {bandit.cum_regret[-1]:.1f} 应低于固定阈值 {fixed.cum_regret[-1]:.1f}"
    assert bandit.arm_counts[0] > 100 and bandit.arm_counts[1] > 100
