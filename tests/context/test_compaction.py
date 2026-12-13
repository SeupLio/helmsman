"""压缩策略测试：四种策略都能降低 token、不产生非法消息序列、外置后可取回原文。"""
from __future__ import annotations

import pathlib
import uuid

import pytest

from helmsman.context.assembler import ContextAssembler
from helmsman.context.compaction import Compactor, make_offload_tool, safe_cut
from helmsman.core.events import Event, EventType
from helmsman.core.state import fold
from helmsman.llm.gateway import LLMResponse, ScriptedLLM
from helmsman.tools.spec import ToolContext

RUN = uuid.uuid4()


def long_state(rounds: int = 12, big_output: int = 3000):
    evs = [Event(run_id=RUN, seq=0, type=EventType.RUN_STARTED,
                 payload={"task": "帮我处理退款并核对积分", "model": "m", "system_prompt": "系统"})]
    seq = 1
    for i in range(rounds):
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.STEP_STARTED, payload={"step": i + 1}))
        seq += 1
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.LLM_COMPLETED,
                         payload={"call_index": i, "step": i + 1,
                                  "response": {"content": f"第{i}轮：我要处理订单 O{1000 + i} 的退款，金额 199 元",
                                               "tool_calls": []},
                                  "usage": {"input_tokens": 100, "output_tokens": 50}, "cost": 0.0}))
        seq += 1
        evs.append(Event(run_id=RUN, seq=seq, type=EventType.TOOL_COMPLETED,
                         payload={"ok": True, "content": "查询结果：" + ("明细数据 " * (big_output // 5 if i % 3 == 0 else 1)),
                                  "call_id": f"c{i}"},
                         idem_key=f"k{i}"))
        seq += 1
    return fold(evs)


@pytest.mark.parametrize("strategy", ["sliding_window", "importance_keep", "offload_window"])
async def test_compaction_reduces_tokens(strategy: str, tmp_path: pathlib.Path) -> None:
    st = long_state()
    c = Compactor(strategy=strategy, keep_recent=4, offload_dir=tmp_path / "off")
    payload = await c.compact(st, target_tokens=500)
    assert payload["upto_message"] > 0
    assert payload["after_tokens"] < payload["before_tokens"]
    assert payload["summary"]


async def test_llm_summary_calls_model(tmp_path: pathlib.Path) -> None:
    st = long_state()
    llm = ScriptedLLM([LLMResponse(content="用户要退款 O1000，金额 199 元，尚未完成", model="summarizer")])
    c = Compactor(strategy="llm_summary", llm=llm, keep_recent=2, offload_dir=tmp_path / "off")
    payload = await c.compact(st, target_tokens=300)
    assert "199" in payload["summary"]
    assert len(llm.calls) == 1


async def test_offload_only_keeps_ref_in_context_and_read_offload_works(tmp_path: pathlib.Path) -> None:
    st = long_state(big_output=6000)
    c = Compactor(strategy="offload_window", keep_recent=2, offload_threshold_tokens=50,
                  offload_dir=tmp_path / "off")
    payload = await c.compact(st, target_tokens=200)
    assert payload["offloads"], "应当有工具输出被外置"
    o = payload["offloads"][0]
    # 直接把外置记录折叠进状态（等价于 tool.offloaded 事件的效果）
    from helmsman.core.state import Compaction

    st.compactions.append(Compaction(index=0, summary=payload["summary"], upto_message=0,
                                     strategy="offload_window"))
    st.logged_offloads[int(o["message_index"])] = o
    ctx = ContextAssembler().build(st, 100000)
    assert any(f"ref={o['ref']}" in str(m.get("content")) for m in ctx.messages)
    raw = (tmp_path / "off" / f"{o['ref']}.txt").read_text(encoding="utf-8")
    assert len(raw) > 1000
    tool = make_offload_tool(tmp_path / "off")
    res = await tool({"ref": o["ref"]}, ToolContext(idem_key="x"))
    assert res.ok and res.content == raw[:20000]


def test_safe_cut_never_starts_with_tool_message() -> None:
    msgs = [{"role": "user", "content": "u"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "tool_call_id": "1", "content": "t"},
            {"role": "tool", "tool_call_id": "2", "content": "t2"},
            {"role": "assistant", "content": "done"}]
    cut = safe_cut(msgs, 2)
    assert msgs[cut]["role"] != "tool"
    assert cut == 4


async def test_compaction_keeps_recent_messages(tmp_path: pathlib.Path) -> None:
    st = long_state(rounds=10)
    c = Compactor(strategy="sliding_window", keep_recent=4, offload_dir=tmp_path / "o")
    payload = await c.compact(st, target_tokens=100)
    assert payload["upto_message"] <= len(st.messages) - 1
    tail = st.messages[payload["upto_message"]:]
    assert tail[-1] == st.messages[-1]
