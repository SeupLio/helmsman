"""上下文分段排布：按稳定性排序，让 Prompt Cache 尽量命中。

原则：越稳定的内容越靠前；会话内前面的段只在“压缩点”或“版本变化”时改变；
历史只追加不改写；变化最频繁的工作区放最后。

前缀指纹 = 段 0–4 + 工具定义的 SHA256（工具定义以 API 参数传入，但同样占据前缀 token）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from ..core.events import canonical_json
from ..core.state import RunState
from ..llm.tokenizer import count_messages_tokens, count_tokens, count_tools_tokens


class Stability(IntEnum):
    SYSTEM = 0
    TOOLS = 1
    SKILLS_INDEX = 2
    LONG_TERM_MEMORY = 3
    HISTORY_CHECKPOINT = 4
    HISTORY_TAIL = 5
    WORKSPACE = 6


@dataclass
class Segment:
    stability: Stability
    messages: list[dict[str, Any]]
    tokens: int = 0


@dataclass
class AssembledContext:
    messages: list[dict[str, Any]]
    prefix_fingerprint: str
    segment_tokens: dict[str, int] = field(default_factory=dict)
    total_tokens: int = 0
    needs_compaction: bool = False


class ContextAssembler:
    def __init__(self, trigger_ratio: float = 0.8, include_skills: bool = True) -> None:
        self.trigger_ratio = trigger_ratio
        self.include_skills = include_skills

    def build(self, state: RunState, budget_tokens: int,
              tools: list[dict[str, Any]] | None = None) -> AssembledContext:
        segs = [
            Segment(Stability.SYSTEM, [{"role": "system", "content": state.system_prompt}]
                    if state.system_prompt else []),
            Segment(Stability.SKILLS_INDEX, self._skills_index(state) if self.include_skills else []),
            Segment(Stability.LONG_TERM_MEMORY, self._memory_block(state)),
            Segment(Stability.HISTORY_CHECKPOINT, self._checkpoint(state)),
            Segment(Stability.HISTORY_TAIL, self._tail(state)),
            Segment(Stability.WORKSPACE, self._workspace(state)),
        ]
        for s in segs:
            s.tokens = count_messages_tokens(s.messages)
        tool_tokens = count_tools_tokens(tools)
        messages = [m for s in sorted(segs, key=lambda x: x.stability) for m in s.messages]
        total = sum(s.tokens for s in segs) + tool_tokens
        prefix_obj = {
            "system": [m for s in segs if s.stability == Stability.SYSTEM for m in s.messages],
            "tools": tools or [],
            "skills": [m for s in segs if s.stability == Stability.SKILLS_INDEX for m in s.messages],
            "memory": [m for s in segs if s.stability == Stability.LONG_TERM_MEMORY for m in s.messages],
            "checkpoint": [m for s in segs if s.stability == Stability.HISTORY_CHECKPOINT for m in s.messages],
        }
        fp = hashlib.sha256(canonical_json(prefix_obj).encode()).hexdigest()[:16]
        seg_tokens = {s.stability.name: s.tokens for s in segs}
        seg_tokens["TOOLS"] = tool_tokens
        return AssembledContext(messages=messages, prefix_fingerprint=fp, segment_tokens=seg_tokens,
                                total_tokens=total, needs_compaction=total > budget_tokens * self.trigger_ratio)

    def _tail(self, state: RunState) -> list[dict[str, Any]]:
        """检查点之后的消息；按其自身下标应用“工具输出外置”替换（保证历史消息不被改写）。"""
        c = state.latest_compaction
        start = c.upto_message if c else 0
        out: list[dict[str, Any]] = []
        for i, m in enumerate(state.messages[start:], start=start):
            info = state.logged_offloads.get(i)
            if info is not None and m.get("role") == "tool":
                repl = {"role": "tool", "tool_call_id": m.get("tool_call_id", ""),
                        "content": f"[工具输出已外置 ref={info.get('ref')} 约 {info.get('tokens')} tokens；"
                                   f"摘要：{info.get('summary')}。需要原文时调用 read_offload(ref)]"}
                out.append(repl)
            else:
                out.append(m)
        return out

    # 下面四个方法的内容在会话内必须是稳定的（相同输入 → 相同字符串），
    # 禁止放入时间戳、随机 ID、“当前第 N 轮”之类的易变信息。
    def _skills_index(self, state: RunState) -> list[dict[str, Any]]:
        if not state.skills_index:
            return []
        lines = "\n".join(f"- {s.name} (v{s.version}): {s.summary}"
                          for s in sorted(state.skills_index, key=lambda x: x.name))
        return [{"role": "system", "content": f"可用 Skills（需要时调用 load_skill 加载全文）：\n{lines}"}]

    def _memory_block(self, state: RunState) -> list[dict[str, Any]]:
        return [{"role": "system", "content": state.session_memory_snapshot}] if state.session_memory_snapshot else []

    def _checkpoint(self, state: RunState) -> list[dict[str, Any]]:
        c = state.latest_compaction
        return [{"role": "system", "content": f"[历史摘要 #{c.index}｜策略 {c.strategy}]\n{c.summary}"}] if c else []

    def _workspace(self, state: RunState) -> list[dict[str, Any]]:
        return [{"role": "user", "content": f"[当前工作区]\n{state.workspace}"}] if state.workspace else []


def volatile_fingerprint(messages: list[dict[str, Any]]) -> str:
    """扫描段 0–4 是否混入易变内容，返回命中的模式（空串表示干净）。"""
    import re

    patterns = [
        (r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", "ISO 时间戳"),
        (r"当前第\s*\d+\s*轮", "轮次计数"),
        (r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}", "UUID"),
    ]
    blob = canonical_json(messages)
    for pat, label in patterns:
        if re.search(pat, blob):
            return label
    return ""


def count_text_tokens(text: str) -> int:
    return count_tokens(text)
