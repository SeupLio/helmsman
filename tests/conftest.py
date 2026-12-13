"""pytest 全局夹具。

真实 Postgres：优先使用 HELM_TEST_DSN；否则用 pgserver 起一个真实 PG 实例（无 docker 环境的替代，
见 docs/decisions/ADR-002）。集成测试不允许 skip：起不来就失败，避免“假装跑过”。
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import uuid

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: 需要真实 Postgres")
    config.addinivalue_line("markers", "gpu: 需要 GPU")
    config.addinivalue_line("markers", "slow: 耗时较长")
    from hypothesis import settings

    settings.register_profile("gate", max_examples=500, deadline=None)
    settings.register_profile("default", max_examples=100, deadline=None)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    dsn = os.environ.get("HELM_TEST_DSN")
    if dsn:
        return dsn
    import pgserver

    data = pathlib.Path(os.environ.get("HELM_PGDATA", "/tmp/helmsman_pgdata"))
    data.mkdir(parents=True, exist_ok=True)
    srv = pgserver.get_server(str(data), cleanup_mode=None)
    srv.psql("SELECT 1;")
    uri = srv.get_uri()
    if uri.startswith("postgresql://"):
        uri = uri.replace("postgresql://", "postgresql://", 1)
    return uri


@pytest.fixture()
async def store(pg_dsn: str):
    from helmsman.core.store import PostgresEventStore

    s = await PostgresEventStore.connect(pg_dsn)
    yield s
    await s.close()


@pytest.fixture()
def sqlite_store(tmp_path: pathlib.Path):
    from helmsman.core.store import SQLiteEventStore

    s = SQLiteEventStore(str(tmp_path / "events.db"))
    yield s
    s.close()


@pytest.fixture()
def run_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture(scope="session")
def event_loop_policy():
    return asyncio.get_event_loop_policy()
