"""事件模型与幂等键。

所有状态变化都以不可变事件写入事件存储；RunState 由事件折叠得到（见 state.py）。

关键不变量：
1. 事件一旦写入不可修改（append-only），run 的完整历史 = 事件流。
2. 幂等键只依赖 (run_id, step, call_index, tool_name, 规范化参数)，
   不依赖时间/随机数/UUID，因此崩溃恢复后重算得到同一个键。
3. LLM 请求哈希只依赖请求语义（模型、消息、工具、采样参数），用于回放分歧检测。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class EventType(str, Enum):
    RUN_STARTED = "run.started"
    STEP_STARTED = "step.started"
    LLM_REQUESTED = "llm.requested"
    LLM_COMPLETED = "llm.completed"
    TOOL_REQUESTED = "tool.requested"
    TOOL_COMPLETED = "tool.completed"
    TOOL_FAILED = "tool.failed"
    TOOL_COMPENSATED = "tool.compensated"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_GRANTED = "approval.granted"
    APPROVAL_DENIED = "approval.denied"
    CONTEXT_COMPACTED = "context.compacted"
    TOOL_OFFLOADED = "tool.offloaded"
    MEMORY_WRITTEN = "memory.written"
    SKILL_LOADED = "skill.loaded"
    OFFLOAD_READ = "offload.read"
    SUBAGENT_SPAWNED = "subagent.spawned"
    SUBAGENT_RETURNED = "subagent.returned"
    BLACKBOARD_WRITTEN = "blackboard.written"
    CLOCK_TICK = "clock.tick"
    RNG_DRAW = "rng.draw"
    RUN_COMPLETED = "run.completed"
    RUN_FAILED = "run.failed"
    RUN_UNCERTAIN = "run.uncertain"


TERMINAL_EVENTS: dict[EventType, str] = {
    EventType.RUN_COMPLETED: "completed",
    EventType.RUN_FAILED: "failed",
    EventType.RUN_UNCERTAIN: "uncertain",
}


class Event(BaseModel):
    run_id: UUID
    seq: int
    type: EventType
    payload: dict[str, Any]
    idem_key: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = {"frozen": True}


def canonical_json(obj: Any) -> str:
    """规范化 JSON：键排序、紧凑分隔符，保证同一语义参数得到同一字符串。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def stable_hash(obj: Any, n: int = 32) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:n]


# KEY DESIGN: 幂等键只依赖“这是哪次运行的第几步第几个调用、调用了什么”，
# 不依赖时间和随机数，因此崩溃恢复后重新计算得到同一个键。
def make_idem_key(run_id: UUID, step: int, call_index: int, tool_name: str, args: dict[str, Any]) -> str:
    return stable_hash({"r": str(run_id), "s": step, "i": call_index, "n": tool_name, "a": args})


def request_hash(model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                 params: dict[str, Any]) -> str:
    """LLM 请求哈希：回放时用于检测“这一步的输入和录制时不一样”。"""
    return hashlib.sha256(
        canonical_json({"m": model, "msg": messages, "t": tools or [], "p": params}).encode("utf-8")
    ).hexdigest()
