"""实验结果溯源：所有写入 experiments/ 的结果 JSON 都必须经过 write_result()。

gate.py 的 provenance 检查依赖这里写入的字段。实现模型不得手写结果文件。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def write_result(path: str | pathlib.Path, metrics: dict[str, Any], config: dict[str, Any], seed: int,
                 extra: dict[str, Any] | None = None, allow_dirty: bool = False) -> pathlib.Path:
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not allow_dirty:
        raise RuntimeError("工作区有未提交的改动：请先 commit，再运行会产出正式结果的实验")
    cfg = json.dumps(config, sort_keys=True, ensure_ascii=False)
    payload = {
        **metrics,
        "config": config,
        "provenance": {
            "git_commit": _git("rev-parse", "HEAD"),
            "dirty": dirty,
            "seed": seed,
            "config_hash": hashlib.sha256(cfg.encode()).hexdigest()[:16],
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "command": " ".join(sys.argv),
            **(extra or {}),
        },
    }
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
