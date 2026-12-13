"""内核语义测试：Saga 逆序补偿、非法参数回传、预算与步数上限、多工具单轮执行。"""
from __future__ import annotations

import pathlib

from helmsman.context.assembler import ContextAssembler
from helmsman.core.events import make_idem_key
from helmsman.core.kernel import Kernel, KernelConfig
from helmsman.core.state import fold
from helmsman.core.store import SQLiteEventStore
from helmsman.llm.gateway import LLMResponse, ScriptedLLM, ToolCallOut
from helmsman.tools.registry import ToolRegistry
from helmsman.tools.spec import FunctionTool, SideEffect, ToolResult, ToolSpec
from tests.support import EffectLedger, build_kernel, make_tools, scripted


async def test_saga_compensates_in_reverse_order(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))

    async def ok_fn(args, ctx):
        ledger.apply_once(ctx.idem_key, 1)
        return ToolResult(ok=True, content={"ok": True}, compensation_token={"key": ctx.idem_key})

    async def comp(result, ctx):
        ledger.compensate((result.compensation_token or {}).get("key", ""))

    async def boom_fn(args, ctx):
        return ToolResult(ok=False, error="业务校验失败：退款金额超过上限", error_kind="business_error")

    tools = ToolRegistry([
        FunctionTool(ToolSpec(name="step_a", description="可补偿 A", parameters={},
                              side_effect=SideEffect.COMPENSABLE), ok_fn, comp),
        FunctionTool(ToolSpec(name="step_b", description="可补偿 B", parameters={},
                              side_effect=SideEffect.COMPENSABLE), ok_fn, comp),
        FunctionTool(ToolSpec(name="step_c", description="可补偿 C", parameters={},
                              side_effect=SideEffect.COMPENSABLE), ok_fn, comp),
        FunctionTool(ToolSpec(name="boom", description="必然失败", parameters={},
                              side_effect=SideEffect.COMPENSABLE), boom_fn),
    ])
    script = scripted([[("step_a", {"n": 1})], [("step_b", {"n": 2})], [("step_c", {"n": 3})],
                       [("boom", {})]])
    k = Kernel(store, ScriptedLLM(script), tools, ContextAssembler(), KernelConfig(max_steps=10))
    rid = await k.run("三步可补偿流程", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "failed"
    keys = [make_idem_key(rid, step, 0, name, {"n": n}) for step, name, n in
            [(1, "step_a", 1), (2, "step_b", 2), (3, "step_c", 3)]]
    assert ledger._load()["compensated"] == list(reversed(keys)), "补偿必须逆序"
    assert ledger.total_effects() == 0


async def test_invalid_json_arguments_are_returned_to_model(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    bad = LLMResponse(content=None, model="scripted",
                      tool_calls=[ToolCallOut(id="c1", name="kv_read", arguments={},
                                              raw_arguments="{不是 JSON", parse_error="JSONDecodeError")])
    good = LLMResponse(content="我修正了参数", model="scripted")
    tools = ToolRegistry(make_tools(ledger))
    k = Kernel(store, ScriptedLLM([bad, good]), tools, ContextAssembler(), KernelConfig(max_steps=5))
    rid = await k.run("参数错误演练", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "completed"
    failed = [e for e in await store.load(rid) if e.type.value == "tool.failed"]
    assert failed and failed[0].payload["error_kind"] == "invalid_args"
    assert ledger.total_effects() == 0


async def test_token_budget_stops_run(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    script = [LLMResponse(content=None, model="scripted",
                          tool_calls=[ToolCallOut(id=f"c{i}", name="kv_read", arguments={})],
                          usage={"input_tokens": 1000, "output_tokens": 10}) for i in range(6)]
    k = Kernel(store, ScriptedLLM(script), ToolRegistry(make_tools(ledger)), ContextAssembler(),
               KernelConfig(max_steps=10, budget_tokens=2500))
    rid = await k.run("预算演练", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "failed"
    assert st.failure_reason == "budget_tokens_exceeded"


async def test_max_steps_stops_run(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    script = [LLMResponse(content=None, model="scripted",
                          tool_calls=[ToolCallOut(id=f"c{i}", name="kv_read", arguments={})])
              for i in range(6)]
    k = Kernel(store, ScriptedLLM(script), ToolRegistry(make_tools(ledger)), ContextAssembler(),
               KernelConfig(max_steps=3))
    rid = await k.run("步数演练", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "failed" and st.failure_reason == "max_steps_exceeded"


async def test_multiple_tool_calls_in_one_round_are_all_executed(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    script = scripted([[("kv_read", {"query": "a"}), ("idem_write", {"amount": 5})]])
    k = build_kernel(store, ledger, script)
    rid = await k.run("并行工具", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert st.tool_calls == 2
    assert ledger.total_effects() == 1
