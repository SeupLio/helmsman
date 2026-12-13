"""子 Agent 上下文隔离与共享黑板 CAS 测试。"""
from __future__ import annotations

import asyncio
import pathlib

import pytest

from helmsman.core.events import EventType
from helmsman.core.state import fold
from helmsman.core.store import SQLiteEventStore
from helmsman.core.subagent import Blackboard, BlackboardConflict, SubagentHost
from helmsman.llm.gateway import ScriptedLLM
from helmsman.tools.registry import ToolRegistry
from tests.support import EffectLedger, build_kernel, make_tools, scripted


async def test_subagent_isolated_context_and_summary(tmp_path: pathlib.Path) -> None:
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    ledger = EffectLedger(tmp_path / "l.json")
    parent = build_kernel(store, ledger, scripted([[("kv_read", {"query": "父任务"})]]))
    pid = await parent.run("父任务：统计退款情况", model="scripted", system_prompt="父系统")
    host = SubagentHost(store, parent)
    child_llm = ScriptedLLM(scripted([[("kv_read", {"query": "子任务"})]], final="子任务结论：退款 3 笔"))
    res = await host.spawn(child_llm, "子任务：统计退款", ToolRegistry(make_tools(ledger)),
                           system_prompt="子系统", max_steps=5)
    assert res.status == "completed"
    assert "退款 3 笔" in res.summary
    parent_state = fold(await store.load(pid))
    assert any(e.type == EventType.SUBAGENT_SPAWNED for e in await store.load(pid))
    assert any(e.type == EventType.SUBAGENT_RETURNED for e in await store.load(pid))
    assert any("子 Agent" in str(m.get("content")) for m in parent_state.messages)
    # 子 run 的消息里没有父任务
    child_state = fold(await store.load(__import__("uuid").UUID(res.child_run_id)))
    assert all("父任务" not in str(m.get("content")) for m in child_state.messages)
    # 父 run 的消息里没有子任务的中间步骤
    assert all("子任务：统计退款" not in str(m.get("content")) for m in parent_state.messages[:3])


async def test_blackboard_cas_detects_conflict_and_retries() -> None:
    bb = Blackboard()
    v0 = await bb.write("plan", {"step": 1})
    assert v0 == 1

    async def writer():
        return await bb.write("plan", {"step": 2}, expected_version=1)

    r = await asyncio.gather(writer(), writer(), return_exceptions=True)
    ok = [x for x in r if isinstance(x, int)]
    conflicts = [x for x in r if isinstance(x, BlackboardConflict)]
    assert len(ok) == 1 and len(conflicts) == 1
    assert bb.conflicts == 1

    async def inc(value):
        return (value or 0) + 1

    await asyncio.gather(*[bb.update_with_retry("counter", inc) for _ in range(5)])
    value, version = await bb.read("counter")
    assert value == 5 and version == 5
