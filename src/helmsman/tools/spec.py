"""工具规格与副作用分级。

exactly-once 的边界（面试必讲）：
- READ / IDEMPOTENT_WRITE：恢复时用同一幂等键重试即可，效果只发生一次（下游需支持幂等键）。
- COMPENSABLE：不能保证只执行一次，但能通过 reconcile() 查询真实状态，失败时可按逆序 compensate() 撤销。
- IRREVERSIBLE：无法保证；执行前必须人工确认，崩溃后进入 uncertain 交人工处理。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field


class SideEffect(str, Enum):
    READ = "read"
    IDEMPOTENT_WRITE = "idempotent_write"
    COMPENSABLE = "compensable"
    IRREVERSIBLE = "irreversible"


class RetryPolicy(BaseModel):
    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 4.0
    retry_on: tuple[str, ...] = ("timeout", "5xx", "rate_limited")


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    side_effect: SideEffect = SideEffect.READ
    timeout_s: float = 30.0
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    version: str = "1.0.0"
    output_trusted: bool = False
    max_output_tokens: int = 1200
    requires_approval: bool = False
    tags: list[str] = Field(default_factory=list)

    def to_openai(self) -> dict[str, Any]:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class ToolResult(BaseModel):
    ok: bool
    content: Any = None
    error: str | None = None
    error_kind: str | None = None
    compensation_token: dict[str, Any] | None = None
    duration_ms: float = 0.0


@dataclass
class ToolContext:
    idem_key: str
    run_id: str = ""
    workdir: Path = Path(".")
    clock: Any = None
    extra: dict[str, Any] = field(default_factory=dict)
    emit: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None

    def now(self) -> list[float]:
        return self.clock.clock() if self.clock is not None else [0.0, 0.0]

    def rand(self) -> float:
        return self.clock.rand() if self.clock is not None else 0.0


class Tool(Protocol):
    spec: ToolSpec

    async def __call__(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...

    async def compensate(self, result: ToolResult, ctx: ToolContext) -> None: ...

    async def reconcile(self, idem_key: str, ctx: ToolContext) -> ToolResult | None: ...


class FunctionTool:
    """把普通 async 函数包装成 Tool。compensate / reconcile 可选。"""

    def __init__(self, spec: ToolSpec, fn: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]],
                 compensate_fn: Callable[[ToolResult, ToolContext], Awaitable[None]] | None = None,
                 reconcile_fn: Callable[[str, ToolContext], Awaitable[ToolResult | None]] | None = None,
                 truth_store: Any = None) -> None:
        self.spec = spec
        self._fn = fn
        self._compensate = compensate_fn
        self._reconcile = reconcile_fn
        self.truth_store = truth_store

    async def __call__(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return await self._fn(args, ctx)

    async def compensate(self, result: ToolResult, ctx: ToolContext) -> None:
        if self._compensate is not None:
            await self._compensate(result, ctx)

    async def reconcile(self, idem_key: str, ctx: ToolContext) -> ToolResult | None:
        if self._reconcile is not None:
            return await self._reconcile(idem_key, ctx)
        return None
