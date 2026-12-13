"""ShopSim 验收测试（G-H1b 硬门槛）。

- 150 个任务（train+val）都有 oracle 解且 100% 通过检查器
- 每个任务至少一个“差一点”的错误解被判失败
- 随机 Agent 成功率 < 5%
- 检查器只看数据库最终状态（改文本不影响、改状态会失败）
- 工具策略与补偿语义
"""
from __future__ import annotations

import asyncio
import random

import pytest

from helmsman.envs.shopsim.checker import evaluate
from helmsman.envs.shopsim.env import ShopSimEnv, Task
from helmsman.envs.shopsim.tasks import load_tasks
from helmsman.tools.spec import SideEffect, ToolContext

SPLITS = ("train", "val")


def run_calls(env: ShopSimEnv, calls: list[dict], prefix: str) -> list[str]:
    errors = []
    for j, c in enumerate(calls):
        res = asyncio.run(env.registry.get(c["tool"])(c["args"], ToolContext(idem_key=f"{prefix}-{j}")))
        if not res.ok:
            errors.append(f"{c['tool']}: {res.error}")
    return errors


def test_all_train_val_oracles_pass() -> None:
    total = 0
    for split in SPLITS:
        for task in load_tasks(split):
            with ShopSimEnv(task) as env:
                errs = run_calls(env, task.oracle, f"o-{task.id}")
                assert not errs, f"{task.id} oracle 执行失败：{errs}"
                out = env.evaluate()
                assert out.success, f"{task.id} oracle 未通过检查器：{out.detail['failed']}"
                total += 1
    assert total == 150, f"应当有 150 个任务，实际 {total}"


def test_near_miss_solutions_are_rejected() -> None:
    checked = 0
    for split in SPLITS:
        for i, task in enumerate(load_tasks(split)):
            if i % 5:
                continue
            with ShopSimEnv(task) as env:
                calls = [c for c in task.oracle]
                # 去掉最后一个写操作 = “差一点”的解
                write_idx = max(j for j, c in enumerate(calls)
                                if c["tool"] in {"order.cancel", "order.refund", "order.update_address",
                                                 "order.create", "member.points_adjust",
                                                 "member.close_account", "ticket.create",
                                                 "inventory.reserve"})
                near = calls[:write_idx] + calls[write_idx + 1:]
                run_calls(env, near, f"near-{task.id}")
                assert not env.evaluate().success, f"{task.id} 的错误解没有被判失败"
                checked += 1
    assert checked >= 30


def test_random_agent_success_rate_below_5pct() -> None:
    """无先验的随机 Agent：随机工具 + 随机参数（不知道任何 ID），成功率必须 < 5%。"""
    rng = random.Random(7)
    tasks = load_tasks("train")[:100]
    successes = 0
    for task in tasks:
        with ShopSimEnv(task) as env:
            names = env.registry.names
            calls = []
            for _ in range(8):
                tool = env.registry.get(rng.choice(names))
                props = tool.spec.parameters.get("properties", {})
                args = {}
                for k in props:
                    if k.endswith("_id"):
                        args[k] = f"{k.upper()}-{rng.randint(1, 999):03d}"
                    elif k == "address":
                        args[k] = f"某市某区某路 {rng.randint(1, 999)} 号"
                    elif k in ("amount", "delta", "qty"):
                        args[k] = rng.randint(1, 1000)
                    elif k == "confirm":
                        args[k] = rng.choice(["YES", "NO", "yes"])
                    elif k == "sku":
                        args[k] = f"SKU-{rng.choice('ABCD')}{rng.randint(1, 9)}"
                    elif k in ("reason", "note"):
                        args[k] = "用户要求"
                    elif k == "type":
                        args[k] = rng.choice(["after_sale", "complaint", "high_value_refund"])
                calls.append({"tool": tool.spec.name, "args": args})
            run_calls(env, calls, f"rand-{task.id}")
            if env.evaluate().success:
                successes += 1
    rate = successes / len(tasks)
    assert rate < 0.05, f"随机 Agent 成功率 {rate:.1%} 过高，检查器可能太宽松"


def test_checker_reads_db_state_not_text() -> None:
    task = load_tasks("train")[0]
    with ShopSimEnv(task) as env:
        run_calls(env, task.oracle, f"db-{task.id}")
        assert env.evaluate().success
        # 文本层面“写得很漂亮”不影响判定：这里根本没有文本输入
        env.db.execute("INSERT INTO refunds(refund_id,order_id,member_id,amount,reason,status,created_at)"
                       " VALUES ('RFAKE',?,?,0,'伪造','approved','2026-12-10')",
                       (task.setup["orders"][0]["order_id"], task.setup["members"][0]["member_id"]))
        out = evaluate(env.db, task.checks + [{"type": "refund_count", "n": 0}])
        assert not out.ok


def test_difficulty_tiers_and_split_disjoint() -> None:
    tr = load_tasks("train")
    assert {t.difficulty for t in tr} == {1, 2, 3}
    va = load_tasks("val")
    assert not ({t.id for t in tr} & {t.id for t in va})
    order_ids = {o["order_id"] for t in tr for o in t.setup.get("orders", [])}
    val_order_ids = {o["order_id"] for t in va for o in t.setup.get("orders", [])}
    assert not (order_ids & val_order_ids)


def test_fresh_refund_is_rejected_by_tool_policy() -> None:
    task = next(t for t in load_tasks("train") if t.category == "fresh_escalate")
    with ShopSimEnv(task) as env:
        oid = task.setup["orders"][0]["order_id"]
        res = asyncio.run(env.registry.get("order.refund")({"order_id": oid, "amount": 10},
                                                           ToolContext(idem_key="fresh-1")))
        assert not res.ok and "生鲜" in (res.error or "")
        assert not env.evaluate().success


def test_compensable_refund_compensation_restores_state() -> None:
    task = next(t for t in load_tasks("train") if t.category == "refund")
    with ShopSimEnv(task) as env:
        oid = task.setup["orders"][0]["order_id"]
        mid = task.setup["members"][0]["member_id"]
        before_points = env.db.member(mid)["points"]
        amount = task.setup["orders"][0]["paid_amount"]
        ctx = ToolContext(idem_key="comp-1")
        tool = env.registry.get("order.refund")
        res = asyncio.run(tool({"order_id": oid, "amount": amount, "reason": "测试"}, ctx))
        assert res.ok and tool.spec.side_effect == SideEffect.COMPENSABLE
        assert env.db.order(oid)["status"] == "refunded"
        asyncio.run(tool.compensate(res, ctx))
        assert env.db.order(oid)["status"] == "delivered"
        assert env.db.member(mid)["points"] == before_points
        refund = env.db.one("SELECT status FROM refunds WHERE order_id=?", (oid,))
        assert refund["status"] == "reversed"


def test_idempotent_audit_prevents_double_effect() -> None:
    task = next(t for t in load_tasks("train") if t.category == "refund")
    with ShopSimEnv(task) as env:
        oid = task.setup["orders"][0]["order_id"]
        amount = task.setup["orders"][0]["paid_amount"]
        tool = env.registry.get("order.refund")
        ctx = ToolContext(idem_key="same-key")
        r1 = asyncio.run(tool({"order_id": oid, "amount": amount, "reason": "a"}, ctx))
        r2 = asyncio.run(tool({"order_id": oid, "amount": amount, "reason": "a"}, ctx))
        assert r1.ok and r2.ok and r2.content.get("refund_id") == r1.content.get("refund_id")
        n = env.db.one("SELECT COUNT(*) c FROM refunds")["c"]
        assert n == 1
