"""运行配置：事件存储、LLM 端点、路径。全部来自环境变量，便于同一份代码在本机/服务器切换。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    dsn: str | None = None
    sqlite_path: Path = Path("runs/helm.db")
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "local-7b"
    judge_base_url: str = "http://127.0.0.1:8001/v1"
    judge_model: str = "judge-8b"
    workdir: Path = Path("runs")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            dsn=os.environ.get("HELM_DSN") or None,
            sqlite_path=Path(os.environ.get("HELM_SQLITE", "runs/helm.db")),
            llm_base_url=os.environ.get("HELM_LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            llm_api_key=os.environ.get("HELM_LLM_API_KEY", "EMPTY"),
            llm_model=os.environ.get("HELM_MODEL", "local-7b"),
            judge_base_url=os.environ.get("HELM_JUDGE_BASE_URL", "http://127.0.0.1:8001/v1"),
            judge_model=os.environ.get("HELM_JUDGE_MODEL", "judge-8b"),
            workdir=Path(os.environ.get("HELM_WORKDIR", "runs")),
        )


async def open_store(settings: Settings):
    """按配置打开事件存储：HELM_DSN 存在则用 Postgres，否则用 SQLite（开发/演示）。"""
    if settings.dsn:
        from .core.store import PostgresEventStore

        return await PostgresEventStore.connect(settings.dsn)
    from .core.store import SQLiteEventStore

    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return SQLiteEventStore(str(settings.sqlite_path))
