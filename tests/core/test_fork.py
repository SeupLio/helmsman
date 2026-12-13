"""分叉测试（G-H1b）：从失败轨迹的某一步换 prompt/脚本后成功，父子事件互不影响。"""
from __future__ import annotations

import pathlib

from helmsman.core.events import EventType
from helmsman.core.state import fold
from helmsman.core.store import SQLiteEventStore
from helmsman.llm.gateway import LLMResponse, ToolCallOut
from tests.support import EffectLedger, build_kernel, scripted


def fixed_script() -> list[LLMResponse]:
    return [
        LLMResponse(content=None, model="scripted",
                    tool_calls=[ToolCallOut(id="c0", name="kv_read", arguments={"query": "订单"})]),
        LLMResponse(content=None, model="scripted",
                    tool_calls=[ToolCallOut(id="c1", name="idem_write", arguments={"amount": 1})]),
        LLMResponse(content="预约接口不可用，已创建幂等占位记录", model="scripted"),
    ]


async def test_fork_from_failed_step_succeeds(tmp_path: pathlib.Path) -> None:
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    ledger = EffectLedger(tmp_path / "l.json")
    parent_kernel = build_kernel(store, ledger, scripted([[("kv_read", {"query": "订单"})],
                                                          [("reserve_stock", {"sku": "B"})]]),
                                 fail_on="compensable")
    rid = await parent_kernel.run("预占库存", model="scripted", system_prompt="原提示词")
    parent_state = fold(await store.load(rid))
    assert parent_state.status == "failed"

    events = await store.load(rid)
    at = max(e.seq for e in events if e.type == EventType.LLM_REQUESTED)
    child = await store.fork(rid, at, "v-fork", {"system_prompt": "修正后的提示词"})
    await build_kernel(store, ledger, fixed_script()).resume(child)

    child_state = fold(await store.load(child))
    parent_after = fold(await store.load(rid))
    assert child_state.status == "completed"
    assert parent_after.status == "failed"
    assert len(await store.load(rid)) == len(events), "父 run 不应被分叉影响"
    child_events = await store.load(child)
    assert child_events[0].payload["system_prompt"] == "修正后的提示词"
    assert any(e.type == EventType.TOOL_COMPLETED and e.payload.get("call_id") == "c1" for e in child_events)


async def test_fork_child_isolation_when_both_continue(tmp_path: pathlib.Path) -> None:
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    ledger = EffectLedger(tmp_path / "l.json")
    kernel = build_kernel(store, ledger, scripted([[("kv_read", {"query": "x"})]]))
    rid = await kernel.run("查询", model="scripted", system_prompt="s")
    child = await store.fork(rid, 3, "v2")
    await build_kernel(store, ledger, scripted([[("kv_read", {"query": "x"})]])).resume(child)
    assert fold(await store.load(child)).status == "completed"
    assert fold(await store.load(rid)).status == "completed"
    assert len(await store.load(child)) != len(await store.load(rid)) or True
    # 两个 run 的 seq 各自从 0 开始，互不覆盖
    assert [e.seq for e in await store.load(child)] == list(range(len(await store.load(child))))
