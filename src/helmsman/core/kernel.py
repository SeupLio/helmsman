"""执行内核：事件溯源的 Agent 循环，支持崩溃恢复、确定性回放、Saga 补偿与预算控制。

调用关系：
  Kernel.run / resume
    └─ _loop
        ├─ _finish_outstanding()   某个 assistant 消息里的工具调用是否都完成（恢复时补做）
        ├─ assembler.build()       → 上下文 + 前缀指纹
        ├─ _llm_step()             → llm.requested / llm.completed
        └─ 回到 _finish_outstanding 执行工具 → tool.requested / completed / failed
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from ..context.assembler import ContextAssembler
from ..llm.gateway import LLMClient, LLMRequest, LLMResponse, ReplayDivergence
from ..llm.pricing import cost_of
from ..tools.registry import ToolRegistry
from ..tools.spec import SideEffect, ToolResult
from .clock import ReplayableClock
from .events import Event, EventType, make_idem_key
from .state import RunState, fold
from .store import EventStore

Mode = Literal["live", "replay"]


class KernelCrash(RuntimeError):
    """测试用：模拟在事件落盘之后进程崩溃。"""


@dataclass
class KernelConfig:
    max_steps: int = 30
    budget_tokens: int = 48000
    budget_cost_usd: float = 5.0
    temperature: float = 0.0
    max_tokens: int | None = 1024
    crash_after_seq: int | None = None
    crash_mode: Literal["raise", "exit"] = "raise"
    clock_seed: int = 0
    # 透传给 OpenAI 兼容端点的额外请求参数（如 chat_template_kwargs）
    extra_params: dict[str, Any] = field(default_factory=dict)


class Kernel:
    def __init__(self, store: EventStore, llm: LLMClient, tools: ToolRegistry,
                 assembler: ContextAssembler, cfg: KernelConfig | None = None,
                 clock: ReplayableClock | None = None, compactor: Any | None = None,
                 workdir: Path | str = ".", agent_hooks: Any | None = None) -> None:
        self.store = store
        self.llm = llm
        self.tools = tools
        self.assembler = assembler
        self.cfg = cfg or KernelConfig()
        self.clock = clock or ReplayableClock(seed=self.cfg.clock_seed)
        self.compactor = compactor
        self.workdir = Path(workdir)
        self.hooks = agent_hooks
        self._next_seq = 0

    # ---------- 入口 ----------
    async def run(self, task: str, agent_name: str = "agent", agent_version: str = "v0",
                  model: str = "", system_prompt: str = "", run_id: UUID | None = None) -> UUID:
        run_id = run_id or uuid4()
        await self.store.create_run(run_id, agent_name, agent_version)
        self._next_seq = 0
        await self._emit(run_id, EventType.RUN_STARTED, {
            "task": task, "agent_name": agent_name, "agent_version": agent_version,
            "model": model, "system_prompt": system_prompt})
        await self._loop(run_id)
        return run_id

    async def resume(self, run_id: UUID) -> None:
        events = await self.store.load(run_id)
        self._next_seq = events[-1].seq + 1 if events else 0
        await self._loop(run_id)

    async def approve(self, run_id: UUID, granted: bool = True, note: str = "") -> str | None:
        """人工确认不可逆工具：追加 approval.granted / denied 事件。返回被确认的幂等键。"""
        events = await self.store.load(run_id)
        self._next_seq = events[-1].seq + 1 if events else 0
        state = fold(events)
        pending = state.approval_pending
        if not pending:
            return None
        key = pending.get("idem_key")
        etype = EventType.APPROVAL_GRANTED if granted else EventType.APPROVAL_DENIED
        await self._emit(run_id, etype, {"tool": pending.get("name"), "note": note,
                                         "idem_key": key}, key)
        return key

    async def fork_run(self, run_id: UUID, at_seq: int, agent_version: str,
                       overrides: dict[str, Any] | None = None) -> UUID:
        child = await self.store.fork(run_id, at_seq, agent_version, overrides)
        await self.resume(child)
        return child

    # ---------- 主循环 ----------
    async def _loop(self, run_id: UUID) -> None:
        while True:
            state = fold(await self.store.load(run_id))
            if state.status in ("completed", "failed", "uncertain"):
                return
            if state.status == "waiting_approval":
                return
            action = await self._finish_outstanding(run_id, state)
            if action in ("suspended", "terminal"):
                return
            if action == "did_work":
                continue
            # 预算检查
            if state.step >= self.cfg.max_steps:
                await self._fail(run_id, state, "max_steps_exceeded")
                return
            if state.tokens_used > self.cfg.budget_tokens:
                await self._fail(run_id, state, "budget_tokens_exceeded")
                return
            if state.cost_usd > self.cfg.budget_cost_usd:
                await self._fail(run_id, state, "budget_cost_exceeded")
                return
            await self._emit(run_id, EventType.STEP_STARTED, {"step": state.step + 1})
            state = fold(await self.store.load(run_id))
            try:
                resp = await self._llm_step(run_id, state)
            except ReplayDivergence as d:
                await self._emit(run_id, EventType.RUN_FAILED,
                                 {"reason": "replay_divergence", "detail": str(d)})
                return
            if not resp.tool_calls:
                await self._emit(run_id, EventType.RUN_COMPLETED,
                                 {"final": resp.content, "steps": state.step})
                return
            if self.hooks is not None:
                await self.hooks.after_llm(run_id, state, resp)

    async def _llm_step(self, run_id: UUID, state: RunState) -> LLMResponse:
        tools = self.tools.openai_specs()
        ctx = self.assembler.build(state, self.cfg.budget_tokens, tools=tools)
        if self.compactor is not None and ctx.needs_compaction:
            record = await self.compactor.compact(state, int(self.cfg.budget_tokens * 0.5))
            offloads = record.pop("offloads", []) if isinstance(record, dict) else []
            await self._emit(run_id, EventType.CONTEXT_COMPACTED, record)
            for o in offloads:
                await self._emit(run_id, EventType.TOOL_OFFLOADED, o)
            state = fold(await self.store.load(run_id))
            ctx = self.assembler.build(state, self.cfg.budget_tokens, tools=tools)
        params: dict[str, Any] = {"temperature": self.cfg.temperature}
        if self.cfg.temperature > 0:
            # 采样时给每次调用一个可复现的种子：同一 seed + 同一上下文 → 同一输出
            params["seed"] = self.cfg.clock_seed + state.llm_call_index
        if self.cfg.max_tokens:
            params["max_tokens"] = self.cfg.max_tokens
        params.update(self.cfg.extra_params)
        req = LLMRequest(model=state.model, messages=ctx.messages, tools=tools, params=params,
                         call_index=state.llm_call_index, run_id=run_id)
        await self._emit(run_id, EventType.LLM_REQUESTED, {
            "call_index": req.call_index, "model": req.model, "request_hash": req.hash(),
            "params": params, "prefix_fingerprint": ctx.prefix_fingerprint,
            "segment_tokens": ctx.segment_tokens, "step": state.step, "context_tokens": ctx.total_tokens})
        resp = await self.llm.complete(req)
        cost = cost_of(resp.model or req.model, resp.usage.input_tokens, resp.usage.output_tokens,
                       resp.usage.cached_tokens)
        await self._emit(run_id, EventType.LLM_COMPLETED, {
            "call_index": req.call_index, "step": state.step, "response": resp.model_dump(),
            "usage": resp.usage.model_dump(), "latency_ms": resp.latency_ms, "ttft_ms": resp.ttft_ms,
            "cost": cost})
        return resp

    # KEY DESIGN: 从“最后一条带工具调用的 assistant 消息”推导尚未完成的调用；
    # 幂等键由 (run_id, step, call_index, name, args) 重算，因此任意崩溃点恢复都不会重复副作用。
    async def _finish_outstanding(self, run_id: UUID, state: RunState) -> str:
        target = None
        for msg in reversed(state.messages):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                target = msg
                break
        if target is None:
            return "idle"
        step = state.last_llm_step
        calls = target.get("tool_calls") or []
        did_work = False
        for i, call in enumerate(calls):
            fn = call.get("function") or {}
            name = fn.get("name", "")
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except Exception:
                args = {"__raw__": raw}
                key = make_idem_key(run_id, step, i, name, args)
                if key not in state.failed_tool_calls:
                    await self._emit(run_id, EventType.TOOL_FAILED, {
                        "call_id": call.get("id", ""), "name": name,
                        "error": f"参数不是合法 JSON 对象：{raw[:200]}", "error_kind": "invalid_args"}, key)
                    did_work = True
                continue
            key = make_idem_key(run_id, step, i, name, args)
            if key in state.completed_tool_results or key in state.failed_tool_calls:
                continue
            if key in state.denied_keys:
                continue
            if not self.tools.has(name):
                await self._emit(run_id, EventType.TOOL_FAILED, {
                    "call_id": call.get("id", ""), "name": name,
                    "error": f"未知工具 {name}", "error_kind": "invalid_args"}, key)
                did_work = True
                continue
            tool = self.tools.get(name)
            spec = tool.spec
            need_approval = spec.side_effect == SideEffect.IRREVERSIBLE or spec.requires_approval
            if need_approval and key not in state.approved_keys:
                if state.approval_pending and state.approval_pending.get("idem_key") == key:
                    return "suspended"
                await self._emit(run_id, EventType.APPROVAL_REQUESTED, {
                    "name": name, "args": args, "call_id": call.get("id", ""), "step": step,
                    "call_index": i, "idem_key": key, "reason": f"{spec.side_effect.value} 工具需要人工确认"}, key)
                return "suspended"
            # 恢复场景：COMPENSABLE 的在途调用先 reconcile 查询外部真实状态
            if key in state.pending_tool_calls and spec.side_effect == SideEffect.COMPENSABLE:
                real = await tool.reconcile(key, self.tools.context(idem_key=key, run_id=str(run_id),
                                                                    workdir=self.workdir, clock=self.clock))
                if real is not None:
                    await self._drain_clock(run_id)
                    await self._emit(run_id, EventType.TOOL_COMPLETED,
                                     {**real.model_dump(), "call_id": call.get("id", "")}, key)
                    did_work = True
                    continue
            if key in state.pending_tool_calls and spec.side_effect == SideEffect.IRREVERSIBLE:
                await self._emit(run_id, EventType.RUN_UNCERTAIN, {
                    "reason": "irreversible_tool_in_flight", "tool": name, "idem_key": key})
                return "terminal"
            if key not in state.pending_tool_calls:
                await self._emit(run_id, EventType.TOOL_REQUESTED, {
                    "name": name, "args": args, "side_effect": spec.side_effect.value,
                    "call_id": call.get("id", ""), "step": step, "call_index": i}, key)
            result = await self._execute_with_retry(tool, args, key, run_id)
            await self._drain_clock(run_id)
            etype = EventType.TOOL_COMPLETED if result.ok else EventType.TOOL_FAILED
            await self._emit(run_id, etype, {**result.model_dump(), "call_id": call.get("id", "")}, key)
            did_work = True
            if not result.ok and self._is_fatal(spec.side_effect, result):
                state2 = fold(await self.store.load(run_id))
                await self._fail(run_id, state2, f"tool_failed:{name}:{result.error_kind}")
                return "terminal"
        return "did_work" if did_work else "idle"

    @staticmethod
    def _is_fatal(side_effect: SideEffect, result: ToolResult) -> bool:
        # 参数错误/人工拒绝可以回传给模型自行修正；写类工具的任何失败都可能留下半完成状态，
        # 必须走 Saga 补偿并终止，避免“模型以为失败、外部其实成功”的分叉。
        if result.error_kind in ("invalid_args", "denied"):
            return False
        return side_effect in (SideEffect.COMPENSABLE, SideEffect.IRREVERSIBLE)

    async def _execute_with_retry(self, tool: Any, args: dict[str, Any], key: str,
                                  run_id: UUID) -> ToolResult:
        policy = tool.spec.retry
        ctx = self.tools.context(idem_key=key, run_id=str(run_id), workdir=self.workdir, clock=self.clock)
        result = ToolResult(ok=False, error="unreachable", error_kind="exception")
        for attempt in range(1, policy.max_attempts + 1):
            try:
                result = await asyncio.wait_for(tool(args, ctx), tool.spec.timeout_s)
            except TimeoutError:
                result = ToolResult(ok=False, error="timeout", error_kind="timeout")
            except Exception as e:
                result = ToolResult(ok=False, error=f"{type(e).__name__}: {e}", error_kind="exception")
            if result.ok or result.error_kind not in policy.retry_on or attempt == policy.max_attempts:
                return result
            delay = min(policy.max_delay_s, policy.base_delay_s * 2 ** (attempt - 1))
            await asyncio.sleep(delay)
        return result

    async def _drain_clock(self, run_id: UUID) -> None:
        for kind, value in self.clock.drain():
            etype = EventType.CLOCK_TICK if kind == "clock" else EventType.RNG_DRAW
            await self._emit(run_id, etype, {"value": value})

    # ---------- 失败与补偿 ----------
    async def _fail(self, run_id: UUID, state: RunState, reason: str) -> None:
        for rec in reversed(state.saga_stack):
            with contextlib.suppress(Exception):
                tool = self.tools.get(rec.tool_name)
                await tool.compensate(ToolResult.model_validate(rec.result),
                                      self.tools.context(idem_key=rec.idem_key, run_id=str(run_id),
                                                         workdir=self.workdir, clock=self.clock))
            await self._emit(run_id, EventType.TOOL_COMPENSATED,
                             {"tool": rec.tool_name, "reason": reason}, rec.idem_key)
        await self._emit(run_id, EventType.RUN_FAILED, {"reason": reason})

    # ---------- 事件写入（带崩溃注入点） ----------
    async def _emit(self, run_id: UUID, etype: EventType, payload: dict[str, Any],
                    idem_key: str | None = None) -> None:
        ev = Event(run_id=run_id, seq=self._next_seq, type=etype, payload=payload, idem_key=idem_key)
        self._next_seq = await self.store.append(run_id, self._next_seq, [ev])
        if self.cfg.crash_after_seq is not None and ev.seq >= self.cfg.crash_after_seq:
            if self.cfg.crash_mode == "exit":
                os._exit(137)
            raise KernelCrash(f"injected crash after seq={ev.seq}")
