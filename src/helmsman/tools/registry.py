"""工具注册表：注册、按名取用、OpenAI 规范导出（顺序稳定）、上下文构造。"""
from __future__ import annotations

from typing import Any

from .spec import Tool, ToolContext, ToolSpec


class ToolNotFound(KeyError):
    pass


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        name = tool.spec.name
        if name in self._tools:
            raise ValueError(f"duplicate tool name: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolNotFound(name)
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[n].spec for n in self.names]

    def openai_specs(self) -> list[dict[str, Any]]:
        return [self._tools[n].spec.to_openai() for n in self.names]

    def context(self, idem_key: str = "", **kw: Any) -> ToolContext:
        return ToolContext(idem_key=idem_key, **kw)

    def subset(self, names: list[str]) -> ToolRegistry:
        return ToolRegistry([self._tools[n] for n in names if n in self._tools])

    def read_only_subset(self) -> ToolRegistry:
        from .spec import SideEffect

        return ToolRegistry([t for t in self._tools.values() if t.spec.side_effect == SideEffect.READ])

    def __len__(self) -> int:
        return len(self._tools)
