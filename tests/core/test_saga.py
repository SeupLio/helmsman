"""Saga 补偿栈测试（DESIGN 里的 core/saga.py 由 CLI 演示与测试使用）。"""
from __future__ import annotations

import asyncio

from helmsman.core.saga import Compensation, CompensationStack


async def test_compensation_is_reverse_order() -> None:
    st = CompensationStack()
    for name in ("a", "b", "c"):
        st.push(Compensation(tool_name=name, idem_key=name, result={}))
    called: list[str] = []

    async def comp(item: Compensation) -> None:
        called.append(item.tool_name)

    order = await st.compensate_reverse(comp)
    assert order == ["c", "b", "a"]
    assert called == ["c", "b", "a"]
    assert len(st) == 0


async def test_failed_compensation_does_not_stop_others() -> None:
    st = CompensationStack()
    st.push(Compensation("ok1", "k1", {}))
    st.push(Compensation("boom", "k2", {}))
    st.push(Compensation("ok2", "k3", {}))
    seen: list[str] = []

    async def comp(item: Compensation) -> None:
        seen.append(item.tool_name)
        if item.tool_name == "boom":
            raise RuntimeError("补偿失败")

    await st.compensate_reverse(comp)
    assert seen == ["ok2", "boom", "ok1"]


def test_remove_by_key() -> None:
    st = CompensationStack()
    st.push(Compensation("a", "k1", {}))
    st.push(Compensation("b", "k2", {}))
    st.remove("k1")
    assert st.order() == ["b"]
