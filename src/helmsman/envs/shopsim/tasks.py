"""任务集加载：train / val / holdout 三个固定拆分，holdout 只允许 `helm release` 读取。"""
from __future__ import annotations

import json
import pathlib
from typing import Any

from .env import Task

TASKS_DIR = pathlib.Path(__file__).with_name("tasks")
SPLITS = ("train", "val", "holdout")


def task_path(split: str) -> pathlib.Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    return TASKS_DIR / f"{split}.jsonl"


def load_tasks(split: str, limit: int | None = None) -> list[Task]:
    path = task_path(split)
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在：先运行 python scripts/build_shopsim.py")
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(Task.from_dict(json.loads(line)))
    return tasks[:limit] if limit else tasks


def load_task(task_id: str) -> Task:
    for split in SPLITS:
        p = task_path(split)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["id"] == task_id:
                    return Task.from_dict(d)
    raise KeyError(f"task {task_id} 不存在")


def split_stats(split: str) -> dict[str, Any]:
    tasks = load_tasks(split)
    by_diff: dict[int, int] = {}
    by_cat: dict[str, int] = {}
    for t in tasks:
        by_diff[t.difficulty] = by_diff.get(t.difficulty, 0) + 1
        by_cat[t.category] = by_cat.get(t.category, 0) + 1
    return {"split": split, "n": len(tasks), "by_difficulty": by_diff, "by_category": by_cat}
