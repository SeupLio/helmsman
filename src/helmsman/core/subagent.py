"""子 Agent 与共享黑板。

要点：
- 子 Agent 拥有独立上下文（独立 run、独立消息历史），只把结构化摘要回传父 Agent，
  避免父上下文被中间过程污染。
- 共享黑板用版本号 CAS：并发写同一键时，旧版本写入失败并可重试，保证不会静默覆盖。
"""
from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from uuid import UUID

from ..context.assembler import ContextAssembler
from ..llm.gateway import LLMClient
from ..tools.registry import ToolRegistry
from .events import EventType
from .kernel import Kernel, KernelConfig
from .state import fold
from .store import EventStore


class BlackboardConflict(RuntimeError):
    def __init__(self, key: str, expected: int | None, actual: int) -> None:
        super().__init__(f"黑板键 {key} 版本冲突：期望 {expected}，实际 {actual}")
        self.key, self.expected, self.actual = key, expected, actual


class Blackboard:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self.writes = 0
        self.conflicts = 0

    async def read(self, key: str) -> tuple[Any, int]:
        async with self._lock:
            item = self._data.get(key)
            return (None, 0) if item is None else (item["value"], item["version"])

    async def write(self, key: str, value: Any, expected_version: int | None = None) -> int:
        async with self._lock:
            cur = self._data.get(key, {"value": None, "version": 0})
            if expected_version is not None and cur["version"] != expected_version:
                self.conflicts += 1
                raise BlackboardConflict(key, expected_version, cur["version"])
            new_version = cur["version"] + 1
            self._data[key] = {"value": value, "version": new_version}
            self.writes += 1
            return new_version

    async def update_with_retry(self, key: str, fn: Callable[[Any], Any], max_retries: int = 5) -> int:
        """乐观并发：读到旧版本 → 计算新值 → CAS 写；冲突时重试。"""
        for attempt in range(max_retries):
            value, version = await self.read(key)
            new_value = fn(value)
            if inspect.isawaitable(new_value):
                new_value = await new_value
            try:
                return await self.write(key, new_value, expected_version=version)
            except BlackboardConflict:
                await asyncio.sleep(0.01 * (attempt + 1))
        raise BlackboardConflict(key, None, -1)


@dataclass
class SubagentResult:
    child_run_id: str
    status: str
    summary: str
    steps: int
    tool_calls: int
    tokens: int


class SubagentHost:
    """在父 run 的事件流里记录 spawn/return；子 run 的事件独立存储。"""

    def __init__(self, store: EventStore, parent: Kernel) -> None:
        self.store = store
        self.parent = parent

    async def spawn(self, llm: LLMClient, task: str, tools: ToolRegistry,
                    agent_name: str = "subagent", system_prompt: str = "",
                    max_steps: int = 8, budget_tokens: int = 12000,
                    model: str = "") -> SubagentResult:
        parent_id = await self._parent_run_id()
        await self.parent._emit(parent_id, EventType.SUBAGENT_SPAWNED,  # noqa: SLF001
                                {"task": task, "agent_name": agent_name, "tools": tools.names})
        child = Kernel(self.store, llm, tools, ContextAssembler(),
                       KernelConfig(max_steps=max_steps, budget_tokens=budget_tokens),
                       workdir=self.parent.workdir)
        child_id = await child.run(task, agent_name=agent_name, agent_version="v0",
                                   model=model or "scripted", system_prompt=system_prompt)
        state = fold(await self.store.load(child_id))
        summary = self._summarize(state.final_answer, state.status, state.tool_calls,
                                  state.failure_reason)
        payload = {"child_run_id": str(child_id), "summary": summary, "status": state.status,
                   "steps": state.step, "tool_calls": state.tool_calls, "tokens": state.tokens_used}
        await self.parent._emit(parent_id, EventType.SUBAGENT_RETURNED, payload)  # noqa: SLF001
        return SubagentResult(child_run_id=str(child_id), status=state.status, summary=summary,
                              steps=state.step, tool_calls=state.tool_calls, tokens=state.tokens_used)

    async def _parent_run_id(self) -> UUID:
        runs = await self.store.list_runs(1)
        if not runs:
            raise RuntimeError("没有父 run")
        return runs[0].run_id

    @staticmethod
    def _summarize(final: str | None, status: str, tool_calls: int, reason: str | None) -> str:
        head = f"状态={status}；工具调用={tool_calls} 次。"
        body = (final or "").strip()
        if not body and reason:
            body = f"失败原因：{reason}"
        return (head + "结论：" + body[:400]).strip()
