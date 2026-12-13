"""测试支撑：三种副作用等级的假工具 + 可脚本化 LLM + 真实落盘副作用计数。

设计要点（与验收手册一致）：
- 副作用计数写在真实文件里，跨进程可见，因此 SIGKILL 后仍能统计“真实执行了多少次”。
- IDEMPOTENT_WRITE 的下游按幂等键去重：重复调用只会产生一次效果，但调用次数会被记录。
- COMPENSABLE 工具支持 reconcile（查询外部真实状态）与 compensate（撤销）。
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any

from helmsman.llm.gateway import LLMResponse, ToolCallOut
from helmsman.tools.spec import FunctionTool, RetryPolicy, SideEffect, ToolContext, ToolResult, ToolSpec


class EffectLedger:
    """真实文件支撑的副作用账本：进程被杀也不丢。"""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        if not self.path.exists():
            self.path.write_text(json.dumps({"effects": {}, "invocations": {}, "reads": 0,
                                             "compensated": []}), encoding="utf-8")

    def _load(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, d: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        os.replace(tmp, self.path)

    def read(self) -> int:
        d = self._load()
        d["reads"] += 1
        self._save(d)
        return d["reads"]

    def write(self, key: str, amount: int = 1) -> int:
        d = self._load()
        d["invocations"][key] = d["invocations"].get(key, 0) + 1
        # 幂等写：同一个键只产生一次效果（applications 记录真正生效次数）
        if key not in d["effects"]:
            d["effects"][key] = {"amount": amount, "applications": 1}
        self._save(d)
        return int(d["effects"][key]["amount"])

    def apply_once(self, key: str, amount: int = 1) -> bool:
        d = self._load()
        first = key not in d["effects"]
        if first:
            d["effects"][key] = {"amount": amount, "applications": 1}
        self._save(d)
        return first

    def compensate(self, key: str) -> None:
        d = self._load()
        d["effects"].pop(key, None)
        d["compensated"].append(key)
        self._save(d)

    def count(self, key: str) -> int:
        e = self._load()["effects"].get(key)
        return int(e["amount"]) if e else 0

    def invocations(self, key: str) -> int:
        return int(self._load()["invocations"].get(key, 0))

    def has(self, key: str) -> bool:
        return key in self._load()["effects"]

    def max_effects_per_key(self) -> int:
        d = self._load()
        return max((int(v["applications"]) for v in d["effects"].values()), default=0)

    def total_effects(self) -> int:
        return len(self._load()["effects"])


def make_tools(ledger: EffectLedger, crash_after_effect: str | None = None,
               fail_on: str | None = None) -> list[FunctionTool]:
    def maybe_crash(name: str) -> None:
        target = crash_after_effect or os.environ.get("HELM_CRASH_AFTER_EFFECT")
        if target and target == name:
            os._exit(137)

    async def read_fn(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        n = ledger.read()
        return ToolResult(ok=True, content={"value": args.get("query", "42"), "reads": n})

    async def idem_write_fn(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        amount = int(args.get("amount", 1))
        effect = ledger.write(ctx.idem_key, amount)
        maybe_crash("idem_write")
        return ToolResult(ok=True, content={"effect": effect, "key": ctx.idem_key[:8]})

    async def compensable_fn(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if fail_on == "compensable" or os.environ.get("HELM_FAIL_TOOL") == "compensable":
            return ToolResult(ok=False, error="inventory service 500", error_kind="5xx")
        first = ledger.apply_once(ctx.idem_key, 1)
        maybe_crash("reserve_stock")
        return ToolResult(ok=True, content={"applied": True, "first": first}, compensation_token={"key": ctx.idem_key})

    async def compensate_compensable(result: ToolResult, ctx: ToolContext) -> None:
        token = result.compensation_token or {}
        if token.get("key"):
            ledger.compensate(token["key"])

    async def reconcile_compensable(key: str, ctx: ToolContext) -> ToolResult | None:
        if ledger.has(key):
            return ToolResult(ok=True, content={"applied": True, "first": False, "reconciled": True},
                              compensation_token={"key": key})
        return None

    async def irreversible_fn(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ledger.apply_once("irreversible:" + ctx.idem_key, 1)
        maybe_crash("irreversible")
        return ToolResult(ok=True, content={"deleted": True})

    return [
        FunctionTool(ToolSpec(name="kv_read", description="只读查询", parameters={"type": "object", "properties": {}},
                              side_effect=SideEffect.READ, retry=RetryPolicy(max_attempts=2)),
                     read_fn),
        FunctionTool(ToolSpec(name="idem_write", description="幂等写：同一幂等键只生效一次",
                              parameters={"type": "object",
                                          "properties": {"amount": {"type": "integer"}}},
                              side_effect=SideEffect.IDEMPOTENT_WRITE), idem_write_fn),
        FunctionTool(ToolSpec(name="reserve_stock", description="可补偿写（预占库存）",
                              parameters={"type": "object", "properties": {}},
                              side_effect=SideEffect.COMPENSABLE),
                     compensable_fn, compensate_compensable, reconcile_compensable),
        FunctionTool(ToolSpec(name="delete_account", description="不可逆写（注销账号）",
                              parameters={"type": "object", "properties": {}},
                              side_effect=SideEffect.IRREVERSIBLE), irreversible_fn),
    ]


def scripted(calls: list[list[tuple[str, dict[str, Any]]]], final: str = "全部完成") -> list[LLMResponse]:
    """把“每轮要调用的工具列表”转成 ScriptedLLM 的脚本。"""
    out: list[LLMResponse] = []
    for i, round_calls in enumerate(calls):
        tcs = [ToolCallOut(id=f"call_{i}_{j}", name=name, arguments=args)
               for j, (name, args) in enumerate(round_calls)]
        out.append(LLMResponse(content=None, tool_calls=tcs, usage={"input_tokens": 100, "output_tokens": 20},
                               model="scripted"))
    out.append(LLMResponse(content=final, model="scripted"))
    return out


STANDARD_CALLS: list[list[tuple[str, dict[str, Any]]]] = [
    [("kv_read", {"query": "order_status"})],
    [("idem_write", {"amount": 2})],
    [("reserve_stock", {"sku": "A-1"})],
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

