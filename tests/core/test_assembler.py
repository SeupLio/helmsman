"""上下文排布测试：前缀指纹稳定性、压缩点变化、易变内容扫描、预算触发压缩。"""
from __future__ import annotations

import pytest

from helmsman.context.assembler import ContextAssembler, volatile_fingerprint
from helmsman.core.events import Event, EventType
from helmsman.core.state import fold

RUN = __import__("uuid").uuid4()


def state_with_rounds(n: int, compact_at: int | None = None):
    evs = [Event(run_id=RUN, seq=0, type=EventType.RUN_STARTED,
                 payload={"task": "任务", "model": "m", "system_prompt": "系统指令"})]
    seq = 1
    for i in range(1, n + 1):
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.STEP_STARTED, payload={"step": i}))
        seq += 1
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.LLM_COMPLETED,
                         payload={"call_index": i - 1, "step": i,
                                  "response": {"content": f"第{i}轮回答", "tool_calls": []},
                                  "usage": {"input_tokens": 50, "output_tokens": 10}, "cost": 0.0}))
        seq += 1
    if compact_at is not None:
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.CONTEXT_COMPACTED,
                         payload={"summary": "前情提要", "upto_message": compact_at, "strategy": "summary"}))
    return fold(evs)


def test_fingerprint_stable_across_20_rounds() -> None:
    a = ContextAssembler()
    fps = set()
    for n in range(1, 21):
        st = state_with_rounds(n)
        fps.add(a.build(st, 100000, tools=[{"name": "t"}]).prefix_fingerprint)
    assert len(fps) == 1, f"无压缩时前缀指纹应保持不变，实际出现 {len(fps)} 种"


def test_fingerprint_changes_only_at_compaction_point() -> None:
    a = ContextAssembler()
    before = a.build(state_with_rounds(5), 100000).prefix_fingerprint
    after_compact = a.build(state_with_rounds(6, compact_at=3), 100000).prefix_fingerprint
    later = a.build(state_with_rounds(9, compact_at=3), 100000).prefix_fingerprint
    assert before != after_compact, "压缩后指纹必须变化"
    assert after_compact == later, "压缩之后继续追加消息不应再改变指纹"


def test_tools_order_and_fingerprint() -> None:
    a = ContextAssembler()
    st = state_with_rounds(2)
    f1 = a.build(st, 100000, tools=[{"name": "a"}, {"name": "b"}]).prefix_fingerprint
    f2 = a.build(st, 100000, tools=[{"name": "a"}, {"name": "b"}]).prefix_fingerprint
    f3 = a.build(st, 100000, tools=[{"name": "b"}, {"name": "a"}]).prefix_fingerprint
    assert f1 == f2
    assert f1 != f3, "工具定义变化必须改变指纹（否则缓存命中率与回放都会错）"


def test_no_volatile_content_in_prefix() -> None:
    a = ContextAssembler()
    ctx = a.build(state_with_rounds(3), 100000)
    assert volatile_fingerprint(ctx.messages[:2]) == ""


def test_volatile_detector_catches_timestamp() -> None:
    assert volatile_fingerprint([{"role": "system", "content": "现在是 2026-12-13T10:00 运行"}]) == "ISO 时间戳"
    assert volatile_fingerprint([{"role": "system", "content": "当前第 3 轮"}]) == "轮次计数"


def test_compaction_triggered_by_budget() -> None:
    a = ContextAssembler(trigger_ratio=0.8)
    st = state_with_rounds(20)
    ctx = a.build(st, 100)
    assert ctx.total_tokens > 80
    assert ctx.needs_compaction
    assert ctx.total_tokens > 0
    assert "TOOLS" in ctx.segment_tokens


@pytest.mark.parametrize("n", [1, 5, 10])
def test_message_order_follows_stability(n: int) -> None:
    a = ContextAssembler()
    st = state_with_rounds(n)
    st.workspace = "草稿"
    ctx = a.build(st, 100000)
    assert ctx.messages[0]["role"] == "system"
    assert "当前工作区" in str(ctx.messages[-1]["content"])
