"""RunState 与事件折叠（reducer）。

RunState 不单独持久化，永远由事件流重建。性质测试（tests/core/test_state_props.py）验证：
  fold(events[:k]) 后再增量 apply(events[k:]) == fold(events)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from .events import TERMINAL_EVENTS, Event, EventType


@dataclass
class PendingCall:
    name: str
    args: dict[str, Any]
    side_effect: str
    call_id: str = ""


@dataclass
class SagaRecord:
    tool_name: str
    idem_key: str
    result: dict[str, Any]


@dataclass
class Compaction:
    index: int
    summary: str
    upto_message: int
    strategy: str = ""
    before_tokens: int = 0
    after_tokens: int = 0


@dataclass
class SkillMeta:
    name: str
    version: str
    summary: str


@dataclass
class RunState:
    run_id: UUID | None = None
    status: str = "running"
    step: int = 0
    model: str = ""
    agent_name: str = ""
    agent_version: str = ""
    system_prompt: str = ""
    task: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_tool_calls: dict[str, PendingCall] = field(default_factory=dict)
    completed_tool_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_tool_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    approved_keys: set[str] = field(default_factory=set)
    denied_keys: set[str] = field(default_factory=set)
    approval_pending: dict[str, Any] | None = None
    saga_stack: list[SagaRecord] = field(default_factory=list)
    llm_call_index: int = 0
    last_llm_step: int = 0
    compactions: list[Compaction] = field(default_factory=list)
    skills_index: list[SkillMeta] = field(default_factory=list)
    session_memory_snapshot: str = ""
    workspace: str = ""
    tokens_used: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    clock_ticks: list[float] = field(default_factory=list)
    rng_draws: list[float] = field(default_factory=list)
    final_answer: str | None = None
    failure_reason: str | None = None
    loaded_skills: dict[str, str] = field(default_factory=dict)
    subagent_summaries: list[dict[str, Any]] = field(default_factory=list)
    memories: list[dict[str, Any]] = field(default_factory=list)
    offload_reads: list[str] = field(default_factory=list)
    logged_offloads: dict[int, dict[str, Any]] = field(default_factory=dict)
    blackboard: dict[str, Any] = field(default_factory=dict)
    budget_exceeded: bool = False

    @property
    def latest_compaction(self) -> Compaction | None:
        return self.compactions[-1] if self.compactions else None

    def messages_after_checkpoint(self) -> list[dict[str, Any]]:
        c = self.latest_compaction
        return self.messages[c.upto_message:] if c else self.messages

    def is_terminal(self) -> bool:
        return self.status in ("completed", "failed", "uncertain")


def _openai_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in calls:
        # 模型可能返回非法 JSON：原样保留（记录 raw_arguments），交给内核判为 invalid_args
        raw = c.get("raw_arguments") if c.get("parse_error") else None
        out.append({
            "id": c.get("id", ""),
            "type": "function",
            "function": {"name": c["name"],
                         "arguments": raw or json.dumps(c.get("arguments") or {}, ensure_ascii=False,
                                                        sort_keys=True)},
        })
    return out


def apply(state: RunState, ev: Event) -> RunState:
    """纯函数式折叠：只修改传入 state（调用方负责复制语义），返回同一个对象。"""
    p, t = ev.payload, ev.type
    if state.run_id is None:
        state.run_id = ev.run_id
    if t == EventType.RUN_STARTED:
        state.model = p.get("model", state.model)
        state.system_prompt = p.get("system_prompt", "")
        state.agent_name = p.get("agent_name", state.agent_name)
        state.agent_version = p.get("agent_version", state.agent_version)
        state.task = p.get("task", "")
        state.messages.append({"role": "user", "content": p.get("task", "")})
    elif t == EventType.STEP_STARTED:
        state.step = p["step"]
    elif t == EventType.LLM_COMPLETED:
        state.llm_calls += 1
        state.llm_call_index = p["call_index"] + 1
        state.last_llm_step = p.get("step", state.step)
        r = p["response"]
        msg: dict[str, Any] = {"role": "assistant", "content": r.get("content")}
        if r.get("tool_calls"):
            msg["tool_calls"] = _openai_tool_calls(r["tool_calls"])
        state.messages.append(msg)
        u = p.get("usage", {})
        state.tokens_used += u.get("input_tokens", 0) + u.get("output_tokens", 0)
        state.cached_tokens += u.get("cached_tokens", 0)
        state.cost_usd += p.get("cost", 0.0)
    elif t == EventType.TOOL_REQUESTED:
        key = ev.idem_key or ""
        state.pending_tool_calls[key] = PendingCall(p["name"], p.get("args", {}), p.get("side_effect", "read"),
                                                   p.get("call_id", ""))
        state.tool_calls += 1
    elif t == EventType.TOOL_COMPLETED:
        key = ev.idem_key or ""
        call = state.pending_tool_calls.pop(key, None)
        state.completed_tool_results[key] = p
        state.messages.append({"role": "tool", "tool_call_id": p.get("call_id", call.call_id if call else ""),
                               "content": str(p.get("content"))})
        if call and call.side_effect == "compensable":
            state.saga_stack.append(SagaRecord(call.name, key, p))
    elif t == EventType.TOOL_FAILED:
        key = ev.idem_key or ""
        call = state.pending_tool_calls.pop(key, None)
        state.failed_tool_calls[key] = p
        state.messages.append({"role": "tool", "tool_call_id": p.get("call_id", call.call_id if call else ""),
                               "content": f"ERROR: {p.get('error')}"})
    elif t == EventType.TOOL_COMPENSATED:
        state.saga_stack = [s for s in state.saga_stack if s.idem_key != ev.idem_key]
    elif t == EventType.APPROVAL_REQUESTED:
        state.status = "waiting_approval"
        state.approval_pending = p
    elif t == EventType.APPROVAL_GRANTED:
        if ev.idem_key:
            state.approved_keys.add(ev.idem_key)
        state.status = "running"
        state.approval_pending = None
    elif t == EventType.APPROVAL_DENIED:
        if ev.idem_key:
            state.denied_keys.add(ev.idem_key)
        state.status = "running"
        state.approval_pending = None
    elif t == EventType.CONTEXT_COMPACTED:
        state.compactions.append(Compaction(
            index=len(state.compactions), summary=p["summary"], upto_message=p["upto_message"],
            strategy=p.get("strategy", ""), before_tokens=p.get("before_tokens", 0),
            after_tokens=p.get("after_tokens", 0)))
    elif t == EventType.MEMORY_WRITTEN:
        state.memories.append(p)
    elif t == EventType.TOOL_OFFLOADED:
        state.logged_offloads[int(p["message_index"])] = p
    elif t == EventType.OFFLOAD_READ:
        state.offload_reads.append(p.get("ref", ""))
    elif t == EventType.SKILL_LOADED:
        state.loaded_skills[p["name"]] = p.get("content", "")
    elif t == EventType.SUBAGENT_SPAWNED:
        pass
    elif t == EventType.SUBAGENT_RETURNED:
        state.subagent_summaries.append(p)
        state.messages.append({"role": "user",
                               "content": f"[子 Agent {p.get('child_run_id', '')[:8]} 返回摘要]\n{p.get('summary', '')}"})
    elif t == EventType.BLACKBOARD_WRITTEN:
        state.blackboard[p["key"]] = {"value": p.get("value"), "version": p.get("version")}
    elif t == EventType.CLOCK_TICK:
        state.clock_ticks.append(float(p["value"]))
    elif t == EventType.RNG_DRAW:
        state.rng_draws.append(float(p["value"]))
    elif t in TERMINAL_EVENTS:
        state.status = TERMINAL_EVENTS[t]
        if t == EventType.RUN_COMPLETED:
            state.final_answer = p.get("final")
        else:
            state.failure_reason = p.get("reason")
    return state


def fold(events: list[Event]) -> RunState:
    s = RunState()
    for ev in events:
        s = apply(s, ev)
    return s
