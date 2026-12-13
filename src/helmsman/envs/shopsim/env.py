"""ShopSim 环境：每个任务一个全新 SQLite 数据库，工具只能通过 registry 访问。"""
from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import uuid
from typing import Any

from ...tools.registry import ToolRegistry
from .checker import CheckOutcome, evaluate
from .db import ShopDB, seed
from .tools import POLICY_PATH, build_tools


@dataclasses.dataclass
class Task:
    id: str
    difficulty: int
    instruction: str
    setup: dict[str, Any]
    checks: list[dict[str, Any]]
    oracle: list[dict[str, Any]]
    category: str = ""
    notes: str = ""

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Task:
        return Task(id=d["id"], difficulty=int(d["difficulty"]), instruction=d["instruction"],
                    setup=d["setup"], checks=d["checks"], oracle=d.get("oracle", []),
                    category=d.get("category", ""), notes=d.get("notes", ""))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Outcome:
    task_id: str
    success: bool
    detail: dict[str, Any]


class ShopSimEnv:
    def __init__(self, task: Task, workdir: str | pathlib.Path | None = None,
                 keep_db: bool = False) -> None:
        self.task = task
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        if workdir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="shopsim_")
            workdir = self._tmp.name
        self.db_path = pathlib.Path(workdir) / f"{task.id}_{uuid.uuid4().hex[:6]}.db"
        self.db = ShopDB(self.db_path)
        seed(self.db, task.setup)
        self.registry = ToolRegistry(build_tools(self.db))
        self.keep_db = keep_db

    @property
    def system_prompt(self) -> str:
        return POLICY_PATH.read_text(encoding="utf-8")

    @property
    def observation(self) -> str:
        return (f"【任务】{self.task.instruction}\n"
                f"（任务编号 {self.task.id}；你可以调用工具查询与办理，完成后直接回复用户。）")

    def evaluate(self) -> Outcome:
        out: CheckOutcome = evaluate(self.db, self.task.checks)
        return Outcome(task_id=self.task.id, success=out.ok, detail=out.to_dict())

    def close(self) -> None:
        if not self.keep_db:
            self.db.close()
            if self._tmp is not None:
                self._tmp.cleanup()
        else:
            self.db.close()

    def __enter__(self) -> ShopSimEnv:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
