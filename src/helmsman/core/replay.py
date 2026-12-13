"""确定性回放：不重新生成任何 LLM 输出，只校验“相同输入 → 相同请求”。

回放做三件事：
1. 从事件流逐步折叠状态，在每个 llm.requested 处用当前上下文重算请求哈希，
   与录制值比较；不同则报告第一处分歧（seq 与 call_index）。
2. 校验 tool.requested 的幂等键可被 (step, call_index, name, args) 重算出来，
   证明事件流自身一致（恢复后不会重复副作用的前提）。
3. 支持 counterfactual：在指定 step 之后替换 system prompt / model，
   回放会立即在该 step 报出分歧 —— 这是“分叉调试”的离线版本。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from ..context.assembler import ContextAssembler
from ..llm.tokenizer import count_tools_tokens
from .events import EventType, make_idem_key, request_hash
from .state import RunState, apply, fold
from .store import EventStore


@dataclass
class ReplayDivergenceInfo:
    seq: int
    step: int
    call_index: int
    kind: str
    detail: str
    recorded: str = ""
    recomputed: str = ""


@dataclass
class ReplayReport:
    run_id: UUID
    ok: bool
    steps_checked: int = 0
    llm_calls_checked: int = 0
    tool_calls_checked: int = 0
    events_checked: int = 0
    divergence: ReplayDivergenceInfo | None = None
    timeline: list[dict[str, Any]] = field(default_factory=list)
    network_calls: int = 0

    def summary(self) -> str:
        if self.ok:
            return (f"回放一致：{self.events_checked} 个事件 / {self.llm_calls_checked} 次 LLM / "
                    f"{self.tool_calls_checked} 次工具调用，网络调用 {self.network_calls} 次")
        d = self.divergence
        assert d is not None
        return f"回放在 seq={d.seq}（step={d.step}, call_index={d.call_index}）分歧：{d.detail}"


class ReplayEngine:
    def __init__(self, store: EventStore, assembler: ContextAssembler, tools_specs: list[dict[str, Any]],
                 budget_tokens: int = 48000, prompt_override: str | None = None,
                 model_override: str | None = None, override_from_step: int | None = None) -> None:
        self.store = store
        self.assembler = assembler
        self.tools_specs = tools_specs
        self.budget_tokens = budget_tokens
        self.prompt_override = prompt_override
        self.model_override = model_override
        self.override_from_step = override_from_step

    async def replay(self, run_id: UUID) -> ReplayReport:
        events = await self.store.load(run_id)
        state = RunState()
        report = ReplayReport(run_id=run_id, ok=True)
        for ev in events:
            report.events_checked += 1
            p = ev.payload
            if ev.type == EventType.LLM_REQUESTED:
                step = int(p.get("step", state.step))
                model = p.get("model", state.model)
                params = p.get("params") or {"temperature": 0.0}
                messages = self.assembler.build(state, self.budget_tokens, tools=self.tools_specs).messages
                if self.prompt_override is not None and (self.override_from_step is None
                                                         or step >= self.override_from_step):
                    messages = [dict(m) for m in messages]
                    if messages and messages[0].get("role") == "system":
                        messages[0]["content"] = self.prompt_override
                    else:
                        messages.insert(0, {"role": "system", "content": self.prompt_override})
                if self.model_override is not None and (self.override_from_step is None
                                                        or step >= self.override_from_step):
                    model = self.model_override
                recalculated = request_hash(model, messages, self.tools_specs, params)
                recorded = p.get("request_hash", "")
                report.steps_checked = max(report.steps_checked, step)
                report.llm_calls_checked += 1
                report.timeline.append({"seq": ev.seq, "step": step, "kind": "llm",
                                        "call_index": p.get("call_index"),
                                        "hash_match": recalculated == recorded,
                                        "tokens": p.get("context_tokens"),
                                        "fingerprint": p.get("prefix_fingerprint")})
                if recalculated != recorded:
                    report.ok = False
                    report.divergence = ReplayDivergenceInfo(
                        seq=ev.seq, step=step, call_index=int(p.get("call_index", -1)),
                        kind="llm_request_hash",
                        detail="重算的请求哈希与录制值不同：上下文/工具/参数在该步发生了变化",
                        recorded=recorded[:16], recomputed=recalculated[:16])
                    return report
            elif ev.type == EventType.TOOL_REQUESTED:
                key = make_idem_key(run_id, int(p.get("step", 0)), int(p.get("call_index", 0)),
                                    p.get("name", ""), p.get("args") or {})
                report.tool_calls_checked += 1
                report.timeline.append({"seq": ev.seq, "step": p.get("step"), "kind": "tool",
                                        "name": p.get("name"), "idem_consistent": key == ev.idem_key})
                if key != ev.idem_key:
                    report.ok = False
                    report.divergence = ReplayDivergenceInfo(
                        seq=ev.seq, step=int(p.get("step", 0)), call_index=int(p.get("call_index", 0)),
                        kind="idem_key_mismatch", detail="工具调用的幂等键无法由事件载荷重算出来",
                        recorded=str(ev.idem_key), recomputed=key)
                    return report
            state = apply(state, ev)
        return report


def summarize_state(state: RunState) -> dict[str, Any]:
    return {"status": state.status, "step": state.step, "llm_calls": state.llm_calls,
            "tool_calls": state.tool_calls, "tokens": state.tokens_used,
            "final": state.final_answer, "reason": state.failure_reason}


async def state_at(store: EventStore, run_id: UUID, upto_seq: int | None = None) -> RunState:
    return fold(await store.load(run_id, upto_seq))


def token_estimate(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    from ..llm.tokenizer import count_messages_tokens

    return count_messages_tokens(messages) + count_tools_tokens(tools)
