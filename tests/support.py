"""测试支撑：从包内 demo 环境导入假工具与账本，避免测试与生产模块重复实现。"""
from __future__ import annotations

import pathlib
from typing import Any

from helmsman.envs.demo import STANDARD_CALLS, EffectLedger, make_tools, scripted
from helmsman.llm.gateway import LLMResponse, ToolCallOut

__all__ = [
    "STANDARD_CALLS",
    "EffectLedger",
    "LLMResponse",
    "ToolCallOut",
    "build_kernel",
    "build_parts",
    "make_tools",
    "new_store",
    "scripted",
]


def build_parts(store: Any, ledger: EffectLedger, script: list[LLMResponse],
                crash_after_seq: int | None = None, crash_mode: str = "raise",
                fail_on: str | None = None, max_steps: int = 10,
                temperature: float = 0.0) -> tuple[Any, Any]:
    from helmsman.context.assembler import ContextAssembler
    from helmsman.core.kernel import Kernel, KernelConfig
    from helmsman.llm.gateway import ScriptedLLM
    from helmsman.tools.registry import ToolRegistry

    tools = ToolRegistry(make_tools(ledger, fail_on=fail_on))
    cfg = KernelConfig(crash_after_seq=crash_after_seq, crash_mode=crash_mode,  # type: ignore[arg-type]
                       max_steps=max_steps, temperature=temperature)
    kernel = Kernel(store, ScriptedLLM(script), tools, ContextAssembler(), cfg, workdir=ledger.path.parent)
    return kernel, tools


def build_kernel(store: Any, ledger: EffectLedger, script: list[LLMResponse],
                 crash_after_seq: int | None = None, crash_mode: str = "raise",
                 fail_on: str | None = None, max_steps: int = 10,
                 temperature: float = 0.0) -> Any:
    return build_parts(store, ledger, script, crash_after_seq, crash_mode, fail_on,
                       max_steps, temperature)[0]


def new_store(tmp_path: pathlib.Path, name: str = "events.db") -> Any:
    from helmsman.core.store import SQLiteEventStore

    return SQLiteEventStore(str(tmp_path / name))
