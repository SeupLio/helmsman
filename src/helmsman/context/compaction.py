"""上下文压缩：四种策略（滑动窗口 / LLM 摘要 / 按重要性保留 / 工具输出外置），可组合。

不变量：
- 压缩只影响“检查点之前”的消息；检查点之后的原始消息永远保留在事件流里。
- 工具输出外置不改写历史消息，而是记录 tool.offloaded 事件，由 assembler 在构建时替换，
  因此回放仍能逐字节复现原始请求。
- 切点不会把 assistant(tool_calls) 与它的 tool 响应拆开，避免产生非法消息序列。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass
from typing import Any

from ..core.state import RunState
from ..llm.gateway import LLMClient, LLMRequest
from ..llm.tokenizer import count_tokens

STRATEGIES = ("sliding_window", "llm_summary", "importance_keep", "offload_window")

_IMPORTANT_HINTS = ("退款", "订单", "地址", "积分", "库存", "金额", "工单", "规则", "禁止", "必须",
                    "失败", "错误", "error", "单号", "会员")


def _msg_text(m: dict[str, Any]) -> str:
    content = str(m.get("content") or "")
    for tc in m.get("tool_calls") or []:
        content += " " + json.dumps(tc, ensure_ascii=False)
    return content


def safe_cut(messages: list[dict[str, Any]], desired: int) -> int:
    """把切点向前调整到安全位置：不能以孤立的 tool 响应开头。"""
    n = len(messages)
    cut = max(0, min(desired, n))
    while cut < n and messages[cut].get("role") == "tool":
        cut += 1
    return cut


def importance_score(m: dict[str, Any], index: int, total: int) -> float:
    text = _msg_text(m)
    score = 0.0
    for h in _IMPORTANT_HINTS:
        if h in text:
            score += 1.0
    if any(ch.isdigit() for ch in text):
        score += 0.5
    if m.get("role") == "user":
        score += 1.5
    if m.get("role") == "tool" and "ERROR" in text.upper():
        score += 1.0
    score += index / max(total, 1)          # 越新越重要
    return score


@dataclass
class CompactionResult:
    payload: dict[str, Any]

    @property
    def offloads(self) -> list[dict[str, Any]]:
        return self.payload.get("offloads", [])


class Compactor:
    def __init__(self, strategy: str = "importance_keep", llm: LLMClient | None = None,
                 keep_recent: int = 6, offload_threshold_tokens: int = 600,
                 offload_dir: pathlib.Path | str = ".helm_offload", summarizer_model: str = "summarizer") -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy}")
        self.strategy = strategy
        self.llm = llm
        self.keep_recent = keep_recent
        self.offload_threshold_tokens = offload_threshold_tokens
        self.offload_dir = pathlib.Path(offload_dir)
        self.summarizer_model = summarizer_model

    async def compact(self, state: RunState, target_tokens: int) -> dict[str, Any]:
        messages = state.messages
        base = state.latest_compaction.upto_message if state.latest_compaction else 0
        tail = messages[base:]
        before_tokens = sum(count_tokens(_msg_text(m)) for m in messages)
        offloads: list[dict[str, Any]] = []
        if self.strategy in ("offload_window",):
            offloads = self._offload_tool_outputs(base, tail, before_tokens)
        keep = min(self.keep_recent, max(len(tail) - 1, 0))
        desired = len(messages) - keep
        cut = safe_cut(messages, desired)
        if cut <= base:
            cut = min(base + 1, len(messages))
        if self.strategy == "sliding_window" or self.strategy == "offload_window":
            summary = self._window_summary(messages, base, cut)
        elif self.strategy == "importance_keep":
            summary = self._importance_summary(messages, base, cut)
        else:
            summary = await self._llm_summary(messages, base, cut)
        after_tokens = before_tokens - sum(count_tokens(_msg_text(m)) for m in messages[base:cut]) \
            + count_tokens(summary)
        return {"strategy": self.strategy, "summary": summary, "upto_message": cut,
                "before_tokens": before_tokens, "after_tokens": max(after_tokens, 0),
                "offloads": offloads, "target_tokens": target_tokens}

    # ---------------- 各策略 ----------------
    def _window_summary(self, messages: list[dict[str, Any]], base: int, cut: int) -> str:
        n = cut - base
        last_user = next((_msg_text(m)[:120] for m in reversed(messages[base:cut])
                          if m.get("role") == "user"), "")
        return (f"已折叠前 {n} 条消息（滑动窗口）。最近一次用户诉求：{last_user}。"
                f"如需细节请重新查询工具。")

    def _importance_summary(self, messages: list[dict[str, Any]], base: int, cut: int) -> str:
        scored = [(importance_score(m, i, len(messages)), i, m)
                  for i, m in enumerate(messages[base:cut], start=base)]
        scored.sort(reverse=True, key=lambda x: x[0])
        picked = sorted(scored[:8], key=lambda x: x[1])
        lines = []
        for _, i, m in picked:
            text = _msg_text(m).replace("\n", " ")
            lines.append(f"- [{m.get('role')}#{i}] {text[:160]}")
        return "重要历史（按重要性保留 8 条）：\n" + "\n".join(lines)

    async def _llm_summary(self, messages: list[dict[str, Any]], base: int, cut: int) -> str:
        if self.llm is None:
            return self._window_summary(messages, base, cut)
        chunk = "\n".join(f"[{m.get('role')}] {_msg_text(m)[:800]}" for m in messages[base:cut])
        req = LLMRequest(model=self.summarizer_model, messages=[
            {"role": "system", "content": "你是对话压缩器。把下面的客服对话压缩成要点摘要，"
                                          "必须保留：订单号、金额、会员、已执行的操作、未完成事项、业务规则依据。"
                                          "不要编造。输出不超过 200 字。"},
            {"role": "user", "content": chunk[:12000]}], params={"temperature": 0.0, "max_tokens": 300},
            call_index=0)
        try:
            resp = await self.llm.complete(req)
            return (resp.content or "").strip() or self._window_summary(messages, base, cut)
        except Exception:  # noqa: BLE001
            return self._window_summary(messages, base, cut)

    def _offload_tool_outputs(self, base: int, tail: list[dict[str, Any]],
                              before_tokens: int) -> list[dict[str, Any]]:
        self.offload_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for i, m in enumerate(tail, start=base):
            if m.get("role") != "tool":
                continue
            text = str(m.get("content") or "")
            tokens = count_tokens(text)
            if tokens < self.offload_threshold_tokens:
                continue
            ref = hashlib.sha256(text.encode()).hexdigest()[:16]
            path = self.offload_dir / f"{ref}.txt"
            if not path.exists():
                path.write_text(text, encoding="utf-8")
            out.append({"message_index": i, "ref": ref, "tokens": tokens,
                        "summary": text[:120].replace("\n", " ")})
        return out


def make_offload_tool(offload_dir: pathlib.Path | str) -> Any:
    """read_offload 工具：模型可以按 ref 取回外置的完整工具输出。"""
    from ..tools.spec import FunctionTool, SideEffect, ToolResult, ToolSpec

    root = pathlib.Path(offload_dir)

    async def fn(args: dict[str, Any], ctx: Any) -> ToolResult:
        ref = str(args.get("ref", ""))
        path = root / f"{ref}.txt"
        if not path.exists():
            return ToolResult(ok=False, error=f"ref {ref} 不存在", error_kind="not_found")
        return ToolResult(ok=True, content=path.read_text(encoding="utf-8")[:20000])

    return FunctionTool(ToolSpec(name="read_offload", description="按 ref 读取被外置的工具输出原文",
                                 parameters={"type": "object", "properties": {"ref": {"type": "string"}},
                                             "required": ["ref"]}, side_effect=SideEffect.READ), fn)
