"""崩溃恢复测试：进程内注入覆盖每个事件边界 + 真实子进程 SIGKILL + 不可逆工具语义。

硬门槛（ACCEPTANCE G-H1a）：
- 每个事件边界崩溃 → resume → 100% 完成
- 每个幂等键的真实副作用次数 = 1
- 在“工具已产生副作用、完成事件未写入”处崩溃 → 恢复后不重复副作用
- 不可逆工具：未确认不执行；执行中崩溃 → uncertain
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import uuid

import pytest

from helmsman.context.assembler import ContextAssembler
from helmsman.core.events import Event, EventType, make_idem_key
from helmsman.core.kernel import KernelCrash
from helmsman.core.state import fold
from helmsman.core.store import SQLiteEventStore
from helmsman.llm.gateway import LLMResponse, ScriptedLLM, ToolCallOut
from helmsman.tools.registry import ToolRegistry
from tests.support import STANDARD_CALLS, EffectLedger, build_kernel, make_tools, new_store, scripted

ROOT = pathlib.Path(__file__).resolve().parents[2]


async def test_inproc_crash_every_boundary(tmp_path: pathlib.Path) -> None:
    """对每个事件边界注入一次崩溃，恢复后任务都完成，且副作用不重复。"""
    checked = 0
    for k in range(1, 26):
        d = tmp_path / f"b{k}"
        d.mkdir()
        ledger = EffectLedger(d / "ledger.json")
        store = new_store(d)
        kernel = build_kernel(store, ledger, scripted(STANDARD_CALLS), crash_after_seq=k)
        crashed = False
        try:
            await kernel.run("演示任务", agent_name="demo", model="scripted", system_prompt="sys")
        except KernelCrash:
            crashed = True
        if not crashed:
            # 该边界已经跑完（事件数少于 k），换下一个
            continue
        before = len(await store.load((await store.list_runs(1))[0].run_id))
        resumed = build_kernel(store, ledger, scripted(STANDARD_CALLS))
        run_id = (await store.list_runs(1))[0].run_id
        await resumed.resume(run_id)
        state = fold(await store.load(run_id))
        assert state.status == "completed", f"crash at seq={k} 未恢复完成：{state.status}"
        assert before >= k
        assert ledger.max_effects_per_key() <= 1, f"crash at seq={k} 出现重复副作用"
        checked += 1
    assert checked >= 10, f"只覆盖了 {checked} 个边界，事件流太短"


async def test_inproc_crash_in_same_step_is_recovered(tmp_path: pathlib.Path) -> None:
    """在工具请求之后、完成之前崩溃：恢复后同一幂等键不重复产生副作用。"""
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    k = build_kernel(store, ledger, scripted(STANDARD_CALLS), crash_after_seq=4)
    with pytest.raises(KernelCrash):
        await k.run("t", model="scripted", system_prompt="s")
    rid = (await store.list_runs(1))[0].run_id
    await build_kernel(store, ledger, scripted(STANDARD_CALLS)).resume(rid)
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert ledger.max_effects_per_key() == 1


async def test_sigkill_child_process(tmp_path: pathlib.Path) -> None:
    """真实子进程 os._exit(137)：父进程接管 resume，任务完成且无重复副作用。"""
    db, ledger = str(tmp_path / "e.db"), str(tmp_path / "l.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "crash_worker.py"),
                        "--db", db, "--ledger", ledger, "--crash-seq", "6"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode in (137, -9), f"子进程没有被杀：rc={p.returncode} {p.stderr[-800:]}"
    store = SQLiteEventStore(db)
    rid = (await store.list_runs(1))[0].run_id
    p2 = subprocess.run([sys.executable, str(ROOT / "scripts" / "crash_worker.py"),
                         "--db", db, "--ledger", ledger, "--resume", str(rid)],
                        capture_output=True, text=True, env=env, timeout=120)
    assert p2.returncode == 0, p2.stderr[-800:]
    st = fold(await SQLiteEventStore(db).load(rid))
    assert st.status == "completed"
    assert EffectLedger(ledger).max_effects_per_key() == 1


async def test_irreversible_tool_requires_approval(tmp_path: pathlib.Path) -> None:
    """不可逆工具未获批准时一定不执行；批准后只执行一次。"""
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    calls = [[("delete_account", {"user": "u1"})]]
    k = build_kernel(store, ledger, scripted(calls))
    rid = await k.run("注销账号", model="scripted", system_prompt="s")
    st = fold(await store.load(rid))
    assert st.status == "waiting_approval"
    assert ledger.total_effects() == 0, "未批准就产生了副作用"

    key = await k.approve(rid, granted=True, note="用户已同意")
    assert key is not None
    await k.resume(rid)
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert ledger.total_effects() == 1


async def test_irreversible_denied_is_not_executed(tmp_path: pathlib.Path) -> None:
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    k = build_kernel(store, ledger, scripted([[("delete_account", {})]]))
    rid = await k.run("注销账号", model="scripted", system_prompt="s")
    await k.approve(rid, granted=False, note="拒绝")
    await k.resume(rid)
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert ledger.total_effects() == 0


async def test_irreversible_in_flight_becomes_uncertain(tmp_path: pathlib.Path) -> None:
    """不可逆工具执行中进程崩溃：恢复时进入 uncertain，不猜测、不重试。"""
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    # 先批准，再让工具在产生副作用后被杀
    calls = [[("delete_account", {})]]
    k = build_kernel(store, ledger, scripted(calls))
    rid = await k.run("注销账号", model="scripted", system_prompt="s")
    await k.approve(rid, granted=True)
    # 手工构造“tool.requested 已写、completed 未写”的状态：直接在 store 追加请求事件
    events = await store.load(rid)
    seq = events[-1].seq + 1
    from helmsman.core.events import Event, EventType, make_idem_key

    key = make_idem_key(rid, 1, 0, "delete_account", {})
    await store.append(rid, seq, [Event(run_id=rid, seq=seq, type=EventType.TOOL_REQUESTED,
                                        payload={"name": "delete_account", "args": {}, "side_effect": "irreversible",
                                                 "call_id": "call_0_0", "step": 1, "call_index": 0},
                                        idem_key=key)])
    await k.resume(rid)
    st = fold(await store.load(rid))
    assert st.status == "uncertain"
    assert ledger.total_effects() == 0


async def test_compensable_pending_reconciles_instead_of_duplicating(tmp_path: pathlib.Path) -> None:
    """可补偿写在途崩溃：resume 先 reconcile 外部状态，不重复执行、不重复副作用。"""
    ledger = EffectLedger(tmp_path / "l.json")
    store = SQLiteEventStore(str(tmp_path / "e.db"))
    rid = uuid.uuid4()
    args = {"sku": "A"}
    key = make_idem_key(rid, 1, 0, "reserve_stock", args)
    # 外部系统里效果已经发生（模拟“执行完但完成事件未写”）
    ledger.apply_once(key, 1)
    await store.create_run(rid, "demo", "v0")
    resp = LLMResponse(content=None, tool_calls=[ToolCallOut(id="c1", name="reserve_stock", arguments=args)],
                       model="scripted")
    evs = [
        Event(run_id=rid, seq=0, type=EventType.RUN_STARTED,
              payload={"task": "预占库存", "model": "scripted", "system_prompt": "s", "agent_name": "demo"}),
        Event(run_id=rid, seq=1, type=EventType.STEP_STARTED, payload={"step": 1}),
        Event(run_id=rid, seq=2, type=EventType.LLM_REQUESTED,
              payload={"call_index": 0, "model": "scripted", "request_hash": "x", "params": {}, "step": 1}),
        Event(run_id=rid, seq=3, type=EventType.LLM_COMPLETED,
              payload={"call_index": 0, "step": 1, "response": resp.model_dump(),
                       "usage": {}, "cost": 0.0}),
        Event(run_id=rid, seq=4, type=EventType.TOOL_REQUESTED,
              payload={"name": "reserve_stock", "args": args, "side_effect": "compensable",
                       "call_id": "c1", "step": 1, "call_index": 0}, idem_key=key),
    ]
    await store.append(rid, 0, evs)
    before = ledger.invocations(key)
    await build_kernel(store, ledger, scripted([])).resume(rid)
    st = fold(await store.load(rid))
    assert st.status == "completed"
    assert ledger.invocations(key) == before, "reconcile 之后不应再次真正执行工具"
    assert ledger.count(key) == 1
