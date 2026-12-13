"""Saga 补偿栈：可补偿写操作按成功顺序入栈，失败时按逆序补偿。

为什么必须逆序：后发生的操作可能依赖先发生操作的结果（例如先扣库存再下单，
撤销时必须先撤单再回库存），顺序错了会破坏外部一致性。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Compensation:
    tool_name: str
    idem_key: str
    result: Any
    label: str = ""


@dataclass
class CompensationStack:
    _items: list[Compensation] = field(default_factory=list)

    def push(self, item: Compensation) -> None:
        self._items.append(item)

    def remove(self, idem_key: str) -> None:
        self._items = [i for i in self._items if i.idem_key != idem_key]

    def order(self) -> list[str]:
        return [i.tool_name for i in self._items]

    def __len__(self) -> int:
        return len(self._items)

    async def compensate_reverse(self, fn: Callable[[Compensation], Awaitable[None]]) -> list[str]:
        """逆序补偿；即使某个补偿失败也继续补偿其余项，返回实际调用的顺序。"""
        called: list[str] = []
        while self._items:
            item = self._items.pop()
            called.append(item.tool_name)
            try:
                await fn(item)
            except Exception:
                # 补偿失败不应阻断其余补偿；调用方通过返回值与事件记录发现
                pass
        return called
