"""Skills：SKILL.md 解析、索引模式、按需加载、语义化版本、准出流水线。

上下文里只放“索引”（名字 + 版本 + 一句摘要），Agent 需要时调用 load_skill 加载全文，
以此节省 token；准出流水线保证坏 Skill 不能上线：
  schema 检查 → 用例数量与 schema → 回归用例真跑（ShopSim 检查器）→ 成本检查
"""
from __future__ import annotations

import asyncio
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from ..core.state import SkillMeta
from ..llm.tokenizer import count_tokens

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
REQUIRED = ("name", "version", "summary", "when_to_use")


@dataclass
class Skill:
    name: str
    version: str
    summary: str
    when_to_use: str
    body: str
    path: pathlib.Path
    tests: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def index_line(self) -> str:
        return f"- {self.name} (v{self.version}): {self.summary}"

    def meta_for_state(self) -> SkillMeta:
        return SkillMeta(name=self.name, version=self.version, summary=self.summary)


def parse_skill(path: pathlib.Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{path} 缺少 YAML front matter")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{path} front matter 未闭合")
    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise ValueError(f"{path} 缺少字段 {missing}")
    if not SEMVER.match(str(meta["version"])):
        raise ValueError(f"{path} version 不是语义化版本：{meta['version']}")
    if len(str(meta["summary"])) > 200:
        raise ValueError(f"{path} summary 超过 200 字")
    tests: list[dict[str, Any]] = []
    tpath = path.with_name("tests.yaml")
    if tpath.exists():
        data = yaml.safe_load(tpath.read_text(encoding="utf-8")) or {}
        tests = data.get("cases") or []
    return Skill(name=str(meta["name"]), version=str(meta["version"]), summary=str(meta["summary"]),
                 when_to_use=str(meta["when_to_use"]), body=body, path=path, tests=tests, meta=meta)


class SkillRegistry:
    def __init__(self, root: pathlib.Path | str) -> None:
        self.root = pathlib.Path(root)
        self.skills: dict[str, Skill] = {}
        if self.root.exists():
            self.reload()

    def reload(self) -> None:
        self.skills = {}
        for p in sorted(self.root.glob("*/SKILL.md")):
            s = parse_skill(p)
            self.skills[s.name] = s

    def metas(self) -> list[SkillMeta]:
        return [s.meta_for_state() for s in self.skills.values()]

    def index_text(self) -> str:
        if not self.skills:
            return ""
        return "可用 Skills（需要时调用 load_skill 加载全文）：\n" + "\n".join(
            s.index_line for s in sorted(self.skills.values(), key=lambda x: x.name))

    def load(self, name: str) -> Skill:
        if name not in self.skills:
            raise KeyError(name)
        return self.skills[name]

    def load_tool(self) -> Any:
        from ..tools.spec import FunctionTool, SideEffect, ToolResult, ToolSpec

        async def fn(args: dict[str, Any], ctx: Any) -> ToolResult:
            name = str(args.get("name", ""))
            if name not in self.skills:
                return ToolResult(ok=False, error=f"Skill {name} 不存在，可用：{sorted(self.skills)}",
                                  error_kind="not_found")
            s = self.skills[name]
            return ToolResult(ok=True, content=f"# Skill {s.name} v{s.version}\n{s.body}")

        return FunctionTool(ToolSpec(
            name="load_skill", description="加载 Skill 全文（上下文里只有索引）",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            side_effect=SideEffect.READ), fn)


def ci_check_skill(path: pathlib.Path, max_tokens: int = 3000, min_cases: int = 3,
                   known_tools: set[str] | None = None, run_regression: bool = True) -> dict[str, Any]:
    """准出检查：返回 {ok, reasons, details}。reasons 必须是人类可读的中文。"""
    reasons: list[str] = []
    details: dict[str, Any] = {}
    try:
        skill = parse_skill(path)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reasons": [f"schema 检查失败：{e}"], "details": details}
    details["name"] = skill.name
    details["version"] = skill.version
    if len(skill.tests) < min_cases:
        reasons.append(f"用例不足：至少需要 {min_cases} 个测试用例，实际 {len(skill.tests)} 个")
    body_tokens = count_tokens(skill.body) + count_tokens(skill.summary) + count_tokens(skill.when_to_use)
    details["tokens"] = body_tokens
    if body_tokens > max_tokens:
        reasons.append(f"成本检查失败：Skill 全文 {body_tokens} tokens 超过上限 {max_tokens}")
    for i, case in enumerate(skill.tests):
        if not case.get("name") or not case.get("task"):
            reasons.append(f"用例 #{i} 缺少 name 或 task")
            continue
        calls = case.get("reference_calls") or []
        if not calls:
            reasons.append(f"用例 {case['name']} 缺少 reference_calls（必须给出可执行参考答案）")
            continue
        if known_tools is not None:
            bad = [c.get("tool") for c in calls if c.get("tool") not in known_tools]
            if bad:
                reasons.append(f"用例 {case['name']} 引用了未知工具 {bad}")
    if run_regression and not reasons:
        fails = run_skill_cases(skill)
        details["regression_failures"] = fails
        reasons.extend(f"回归用例失败：{f}" for f in fails)
    details["n_cases"] = len(skill.tests)
    return {"ok": not reasons, "reasons": reasons, "details": details}


def run_skill_cases(skill: Skill) -> list[str]:
    """真跑每个用例的 reference_calls，并用检查器判定最终数据库状态。"""
    from ..envs.shopsim.checker import evaluate
    from ..envs.shopsim.env import ShopSimEnv, Task
    from ..tools.spec import ToolContext

    failures: list[str] = []
    for case in skill.tests:
        setup = case.get("setup") or {"members": [], "products": [], "orders": []}
        checks = case.get("checks") or []
        task = Task(id=f"skill-{skill.name}-{case['name']}", difficulty=1, instruction=case["task"],
                    setup=setup, checks=checks, oracle=[])
        with ShopSimEnv(task) as env:
            for j, call in enumerate(case["reference_calls"]):
                tool = env.registry.get(call["tool"])
                res = asyncio.run(tool(call.get("args") or {}, ToolContext(idem_key=f"{case['name']}-{j}")))
                if not res.ok:
                    failures.append(f"{case['name']} 第 {j} 步 {call['tool']} 失败：{res.error}")
                    break
            else:
                out = evaluate(env.db, checks)
                if not out.ok:
                    failures.append(f"{case['name']} 最终状态不符合预期：{out.failed}")
    return failures


def build_known_tools() -> set[str]:
    from ..envs.shopsim.db import ShopDB
    from ..envs.shopsim.tools import build_tools

    db = ShopDB(":memory:")
    names = {t.spec.name for t in build_tools(db)}
    db.close()
    return names
