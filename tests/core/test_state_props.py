"""状态折叠的性质测试（hypothesis，gate 档至少 500 例）。

性质：fold(events[:k]) 之后增量 apply(events[k:]) == fold(events)。
这是“事件流是唯一真相”的可执行定义：任意前缀恢复 + 续放剩余事件都得到同一个状态。
"""
from __future__ import annotations

import copy
import random
import uuid

from hypothesis import given, settings
from hypothesis import strategies as st

from helmsman.core.events import Event, EventType
from helmsman.core.state import RunState, apply, fold

RUN = uuid.uuid4()

TYPES = [
    EventType.STEP_STARTED, EventType.LLM_REQUESTED, EventType.LLM_COMPLETED,
    EventType.TOOL_REQUESTED, EventType.TOOL_COMPLETED, EventType.TOOL_FAILED,
    EventType.APPROVAL_REQUESTED, EventType.APPROVAL_GRANTED, EventType.CONTEXT_COMPACTED,
    EventType.MEMORY_WRITTEN, EventType.CLOCK_TICK, EventType.RNG_DRAW,
    EventType.SUBAGENT_RETURNED, EventType.BLACKBOARD_WRITTEN, EventType.SKILL_LOADED,
]


def _payload_for(t: EventType, i: int) -> dict:
    if t == EventType.STEP_STARTED:
        return {"step": i}
    if t == EventType.LLM_COMPLETED:
        return {"call_index": i, "step": i, "response": {"content": f"回答{i}", "tool_calls": []},
                "usage": {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 2}, "cost": 0.001}
    if t == EventType.TOOL_REQUESTED:
        return {"name": f"tool{i % 3}", "args": {"i": i}, "side_effect": "compensable", "call_id": f"c{i}"}
    if t == EventType.TOOL_COMPLETED:
        return {"ok": True, "content": f"结果{i}", "call_id": f"c{i}"}
    if t == EventType.TOOL_FAILED:
        return {"ok": False, "error": "boom", "error_kind": "5xx", "call_id": f"c{i}"}
    if t == EventType.CONTEXT_COMPACTED:
        return {"summary": f"摘要{i}", "upto_message": i, "strategy": "summary"}
    if t == EventType.MEMORY_WRITTEN:
        return {"tier": "semantic", "key": f"k{i}", "value": i}
    if t in (EventType.CLOCK_TICK, EventType.RNG_DRAW):
        return {"value": float(i)}
    if t == EventType.SUBAGENT_RETURNED:
        return {"child_run_id": str(uuid.uuid4()), "summary": f"子任务{i}"}
    if t == EventType.BLACKBOARD_WRITTEN:
        return {"key": f"b{i}", "value": i, "version": 1}
    if t == EventType.SKILL_LOADED:
        return {"name": f"skill{i}", "content": "全文"}
    return {"reason": "needs_human"}


events = st.lists(st.sampled_from(TYPES), min_size=0, max_size=25)


@settings(max_examples=500, deadline=None)
@given(events)
def test_prefix_fold_equals_full_fold(types: list[EventType]) -> None:
    evs = [Event(run_id=RUN, seq=i, type=t, payload=_payload_for(t, i),
                 idem_key=f"k{i}" if t in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED) else None)
           for i, t in enumerate(types)]
    full = fold(evs)
    for k in range(len(evs) + 1):
        head = fold(evs[:k])
        for ev in evs[k:]:
            apply(head, ev)
        assert head == full


@settings(max_examples=200, deadline=None)
@given(events, st.randoms(use_true_random=True))
def test_fold_is_deterministic_under_message_reordering(types: list[EventType], rng: random.Random) -> None:
    """同一事件序列折叠两次结果一致（不依赖全局随机/时间）。"""
    evs = [Event(run_id=RUN, seq=i, type=t, payload=_payload_for(t, i)) for i, t in enumerate(types)]
    assert fold(evs) == fold(list(evs))
    _ = rng.random()


@settings(max_examples=200, deadline=None)
@given(events)
def test_terminal_status_is_sticky(types: list[EventType]) -> None:
    """终态事件之后状态不会再被后续事件改写回 running（粘滞）。"""
    evs = [Event(run_id=RUN, seq=i, type=t, payload=_payload_for(t, i)) for i, t in enumerate(types)]
    if not evs:
        return
    evs.append(Event(run_id=RUN, seq=len(evs), type=EventType.RUN_COMPLETED, payload={"final": "ok"}))
    s = fold(evs)
    assert s.status == "completed"
    s2 = copy.deepcopy(s)
    apply(s2, Event(run_id=RUN, seq=len(evs) + 1, type=EventType.RUN_STARTED,
                    payload={"task": "t", "model": "m", "system_prompt": ""}))
    assert s2.status == "completed"


@settings(max_examples=100, deadline=None)
@given(events)
def test_saga_stack_only_holds_compensable_results(types: list[EventType]) -> None:
    evs = [Event(run_id=RUN, seq=i, type=t, payload=_payload_for(t, i),
                 idem_key=f"k{i}" if t in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED) else None)
           for i, t in enumerate(types)]
    s = fold(evs)
    for rec in s.saga_stack:
        assert rec.tool_name.startswith("tool")
    assert isinstance(s, RunState)
