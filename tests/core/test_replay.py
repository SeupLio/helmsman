"""确定性回放测试（ACCEPTANCE G-H1a 硬门槛）。

- 录制 20 条轨迹 → 回放：0 次网络调用、逐事件一致
- 篡改第 k 步 prompt → 报出的分歧步 = k
- 回放不重新生成：网络层计数为 0，且工具不被真正执行
"""
from __future__ import annotations

import pathlib

import pytest

from helmsman.context.assembler import ContextAssembler
from helmsman.core.replay import ReplayEngine
from helmsman.core.state import fold
from helmsman.core.store import PostgresEventStore
from tests.support import EffectLedger, build_parts, scripted

pytestmark = pytest.mark.integration


def plan_for(i: int) -> list[list[tuple[str, dict]]]:
    rounds = [
        [("kv_read", {"query": f"q{i}"})],
        [("idem_write", {"amount": 1})],
        [("reserve_stock", {"sku": f"S{i}"})],
        [("kv_read", {"query": "再确认"}), ("idem_write", {"amount": 3})],
    ]
    return rounds[: 1 + (i % 4)]


async def record(store: PostgresEventStore, tmp_path: pathlib.Path, i: int):
    ledger = EffectLedger(tmp_path / f"l{i}.json")
    kernel, tools = build_parts(store, ledger, scripted(plan_for(i)))
    rid = await kernel.run(f"任务{i}", agent_name="demo", agent_version="v1", model="scripted",
                           system_prompt="你是演练助手")
    return rid, tools


@pytest.mark.parametrize("i", list(range(20)))
async def test_replay_20_trajectories_is_offline_and_identical(store: PostgresEventStore,
                                                               tmp_path: pathlib.Path, i: int) -> None:
    rid, tools = await record(store, tmp_path, i)
    engine = ReplayEngine(store, ContextAssembler(), tools.openai_specs())
    report = await engine.replay(rid)
    assert report.ok, report.summary()
    assert report.network_calls == 0
    assert report.llm_calls_checked >= 1
    assert report.tool_calls_checked == sum(len(r) for r in plan_for(i))
    # 回放后状态与录制一致
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert st.llm_calls == report.llm_calls_checked


async def test_replay_reports_divergence_at_tampered_prompt_step(store: PostgresEventStore,
                                                                 tmp_path: pathlib.Path) -> None:
    rid, tools = await record(store, tmp_path, 3)
    k = 2
    engine = ReplayEngine(store, ContextAssembler(), tools.openai_specs(),
                          prompt_override="你是被篡改的助手", override_from_step=k)
    report = await engine.replay(rid)
    assert not report.ok
    assert report.divergence is not None
    assert report.divergence.step == k, f"应报第 {k} 步分歧，实际 {report.divergence.step}"
    assert report.divergence.kind == "llm_request_hash"


async def test_replay_reports_divergence_at_model_override(store: PostgresEventStore,
                                                           tmp_path: pathlib.Path) -> None:
    rid, tools = await record(store, tmp_path, 2)
    engine = ReplayEngine(store, ContextAssembler(), tools.openai_specs(),
                          model_override="another-model", override_from_step=1)
    report = await engine.replay(rid)
    assert not report.ok and report.divergence is not None
    assert report.divergence.step == 1


async def test_replay_does_not_touch_tool_effects(store: PostgresEventStore,
                                                  tmp_path: pathlib.Path) -> None:
    rid, tools = await record(store, tmp_path, 1)
    ledger = EffectLedger(tmp_path / "l1.json")
    before = ledger.total_effects()
    report = await ReplayEngine(store, ContextAssembler(), tools.openai_specs()).replay(rid)
    assert report.ok
    assert ledger.total_effects() == before, "回放不应真正执行工具"
    assert report.network_calls == 0
