"""事件存储：Postgres（生产/集成测试）与 SQLite（单测与本地开发）两种实现，语义一致。

核心不变量：
- append-only；主键 (run_id, seq) 提供乐观并发：两个写者写同一 seq，后者得 ConcurrencyError。
- (run_id, idem_key, type) 唯一索引：同一个工具调用的完成事件只可能被记录一次。
- fork = 一条 INSERT ... SELECT 复制前缀事件 + 记录血缘，父子 run 的事件完全独立。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID, uuid4

from .events import TERMINAL_EVENTS, Event, EventType

PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id        UUID PRIMARY KEY,
  parent_run_id UUID REFERENCES runs(run_id),
  forked_at_seq BIGINT,
  agent_name    TEXT NOT NULL,
  agent_version TEXT NOT NULL,
  status        TEXT NOT NULL,
  created_at    TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS events (
  run_id     UUID   NOT NULL REFERENCES runs(run_id),
  seq        BIGINT NOT NULL,
  type       TEXT   NOT NULL,
  payload    JSONB  NOT NULL,
  idem_key   TEXT,
  created_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (run_id, seq)
);
CREATE UNIQUE INDEX IF NOT EXISTS events_idem ON events(run_id, idem_key, type) WHERE idem_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS events_type ON events(type);
"""

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id        TEXT PRIMARY KEY,
  parent_run_id TEXT,
  forked_at_seq INTEGER,
  agent_name    TEXT NOT NULL,
  agent_version TEXT NOT NULL,
  status        TEXT NOT NULL,
  created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  run_id     TEXT   NOT NULL,
  seq        INTEGER NOT NULL,
  type       TEXT   NOT NULL,
  payload    TEXT   NOT NULL,
  idem_key   TEXT,
  created_at TEXT   NOT NULL,
  PRIMARY KEY (run_id, seq)
);
CREATE UNIQUE INDEX IF NOT EXISTS events_idem ON events(run_id, idem_key, type)
  WHERE idem_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS events_type ON events(type);
"""


class ConcurrencyError(RuntimeError):
    """expected_next_seq 与实际不符：有另一个写者，或调用方状态过期。"""


@dataclass
class RunRecord:
    run_id: UUID
    agent_name: str
    agent_version: str
    status: str
    parent_run_id: UUID | None = None
    forked_at_seq: int | None = None
    created_at: datetime | None = None


class EventStore(Protocol):
    async def create_run(self, run_id: UUID, agent_name: str, agent_version: str,
                         parent_run_id: UUID | None = None, forked_at_seq: int | None = None) -> None: ...
    async def append(self, run_id: UUID, expected_next_seq: int, events: list[Event]) -> int: ...
    async def load(self, run_id: UUID, upto_seq: int | None = None) -> list[Event]: ...
    async def fork(self, run_id: UUID, at_seq: int, agent_version: str,
                   overrides: dict[str, Any] | None = None) -> UUID: ...
    async def get_run(self, run_id: UUID) -> RunRecord | None: ...
    async def list_runs(self, limit: int = 20) -> list[RunRecord]: ...


def _validate(events: list[Event], run_id: UUID, expected: int) -> None:
    for i, ev in enumerate(events):
        if ev.seq != expected + i:
            raise ValueError(f"event seq must be contiguous: expected {expected + i}, got {ev.seq}")
        if ev.run_id != run_id:
            raise ValueError("event belongs to a different run")


def _apply_status(events: list[Event]) -> str | None:
    status = None
    for ev in events:
        if ev.type in TERMINAL_EVENTS:
            status = TERMINAL_EVENTS[ev.type]
    return status


class PostgresEventStore:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    @classmethod
    async def connect(cls, dsn: str, min_size: int = 2, max_size: int = 8) -> PostgresEventStore:
        import asyncpg

        pool = await asyncpg.create_pool(dsn=dsn, min_size=min_size, max_size=max_size)
        store = cls(pool)
        await store.init_schema()
        return store

    async def init_schema(self) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(PG_SCHEMA)

    async def close(self) -> None:
        await self._pool.close()

    async def create_run(self, run_id: UUID, agent_name: str, agent_version: str,
                         parent_run_id: UUID | None = None, forked_at_seq: int | None = None) -> None:
        await self._pool.execute(
            """INSERT INTO runs(run_id, parent_run_id, forked_at_seq, agent_name, agent_version, status)
               VALUES ($1,$2,$3,$4,$5,'running')""",
            run_id, parent_run_id, forked_at_seq, agent_name, agent_version,
        )

    async def append(self, run_id: UUID, expected_next_seq: int, events: list[Event]) -> int:
        _validate(events, run_id, expected_next_seq)
        async with self._pool.acquire() as conn, conn.transaction():
            # 单写者约束：run 级 advisory lock，避免多协程交错写同一 run 时把 seq 撞乱
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", str(run_id))
            try:
                await conn.executemany(
                    """INSERT INTO events(run_id, seq, type, payload, idem_key, created_at)
                       VALUES ($1,$2,$3,$4::jsonb,$5,$6)""",
                    [(ev.run_id, ev.seq, ev.type.value, json.dumps(ev.payload, ensure_ascii=False),
                      ev.idem_key, ev.created_at) for ev in events],
                )
            except Exception as e:  # asyncpg 的唯一约束异常在事务里包了一层
                name = type(e).__name__
                if "UniqueViolation" in name or "unique" in str(e).lower():
                    raise ConcurrencyError(str(e)) from e
                raise
            status = _apply_status(events)
            if status:
                await conn.execute("UPDATE runs SET status=$2 WHERE run_id=$1", run_id, status)
        return expected_next_seq + len(events)

    async def load(self, run_id: UUID, upto_seq: int | None = None) -> list[Event]:
        rows = await self._pool.fetch(
            """SELECT run_id, seq, type, payload, idem_key, created_at FROM events
               WHERE run_id=$1 AND ($2::bigint IS NULL OR seq <= $2) ORDER BY seq""",
            run_id, upto_seq,
        )
        return [Event(run_id=r["run_id"], seq=r["seq"], type=EventType(r["type"]),
                      payload=json.loads(r["payload"]) if isinstance(r["payload"], str) else r["payload"],
                      idem_key=r["idem_key"], created_at=r["created_at"]) for r in rows]

    # KEY DESIGN: 分叉 = 复制前缀 + 记录血缘 + 应用反事实覆盖，之后以 live 模式继续
    async def fork(self, run_id: UUID, at_seq: int, agent_version: str,
                   overrides: dict[str, Any] | None = None) -> UUID:
        new_id = uuid4()
        overrides = overrides or {}
        async with self._pool.acquire() as conn, conn.transaction():
            parent = await conn.fetchrow("SELECT agent_name FROM runs WHERE run_id=$1", run_id)
            if parent is None:
                raise KeyError(run_id)
            await conn.execute(
                """INSERT INTO runs(run_id, parent_run_id, forked_at_seq, agent_name, agent_version, status)
                   VALUES ($1,$2,$3,$4,$5,'running')""",
                new_id, run_id, at_seq, parent["agent_name"], agent_version,
            )
            await conn.execute(
                """INSERT INTO events(run_id, seq, type, payload, idem_key, created_at)
                   SELECT $1, seq, type, payload, idem_key, created_at FROM events
                   WHERE run_id=$2 AND seq <= $3""",
                new_id, run_id, at_seq,
            )
            if overrides:
                await self._apply_overrides(conn, new_id, at_seq, overrides)
        return new_id

    @staticmethod
    async def _apply_overrides(conn: Any, new_id: UUID, at_seq: int, overrides: dict[str, Any]) -> None:
        if "system_prompt" in overrides or "model" in overrides:
            row = await conn.fetchrow(
                "SELECT payload FROM events WHERE run_id=$1 AND type='run.started'", new_id)
            if row is not None:
                payload = json.loads(row["payload"]) if isinstance(row["payload"], str) else row["payload"]
                for k in ("system_prompt", "model"):
                    if k in overrides:
                        payload[k] = overrides[k]
                await conn.execute(
                    "UPDATE events SET payload=$3::jsonb WHERE run_id=$1 AND type='run.started' AND seq=$2",
                    new_id, 0, json.dumps(payload, ensure_ascii=False))

    async def get_run(self, run_id: UUID) -> RunRecord | None:
        r = await self._pool.fetchrow(
            "SELECT run_id, parent_run_id, forked_at_seq, agent_name, agent_version, status, created_at "
            "FROM runs WHERE run_id=$1", run_id)
        return None if r is None else RunRecord(
            run_id=r["run_id"], agent_name=r["agent_name"], agent_version=r["agent_version"],
            status=r["status"], parent_run_id=r["parent_run_id"], forked_at_seq=r["forked_at_seq"],
            created_at=r["created_at"])

    async def list_runs(self, limit: int = 20) -> list[RunRecord]:
        rows = await self._pool.fetch(
            "SELECT run_id, parent_run_id, forked_at_seq, agent_name, agent_version, status, created_at "
            "FROM runs ORDER BY created_at DESC LIMIT $1", limit)
        return [RunRecord(run_id=r["run_id"], agent_name=r["agent_name"], agent_version=r["agent_version"],
                          status=r["status"], parent_run_id=r["parent_run_id"],
                          forked_at_seq=r["forked_at_seq"], created_at=r["created_at"]) for r in rows]


class SQLiteEventStore:
    """单测与无 Postgres 环境下的等价实现（真实 SQLite，不做内存假存储）。"""

    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SQLITE_SCHEMA)
        self._lock = threading.RLock()

    async def create_run(self, run_id: UUID, agent_name: str, agent_version: str,
                         parent_run_id: UUID | None = None, forked_at_seq: int | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO runs(run_id,parent_run_id,forked_at_seq,agent_name,agent_version,status,created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (str(run_id), str(parent_run_id) if parent_run_id else None, forked_at_seq,
                 agent_name, agent_version, "running", datetime.now(timezone.utc).isoformat()))
            self._db.commit()

    async def append(self, run_id: UUID, expected_next_seq: int, events: list[Event]) -> int:
        _validate(events, run_id, expected_next_seq)
        with self._lock:
            try:
                self._db.executemany(
                    "INSERT INTO events(run_id,seq,type,payload,idem_key,created_at) VALUES (?,?,?,?,?,?)",
                    [(str(ev.run_id), ev.seq, ev.type.value, json.dumps(ev.payload, ensure_ascii=False),
                      ev.idem_key, ev.created_at.isoformat()) for ev in events])
            except sqlite3.IntegrityError as e:
                self._db.rollback()
                raise ConcurrencyError(str(e)) from e
            status = _apply_status(events)
            if status:
                self._db.execute("UPDATE runs SET status=? WHERE run_id=?", (status, str(run_id)))
            self._db.commit()
        return expected_next_seq + len(events)

    async def load(self, run_id: UUID, upto_seq: int | None = None) -> list[Event]:
        with self._lock:
            cur = self._db.execute(
                "SELECT run_id,seq,type,payload,idem_key,created_at FROM events WHERE run_id=?"
                + (" AND seq<=?" if upto_seq is not None else "") + " ORDER BY seq",
                (str(run_id),) if upto_seq is None else (str(run_id), upto_seq))
            rows = cur.fetchall()
        return [Event(run_id=UUID(r[0]), seq=r[1], type=EventType(r[2]), payload=json.loads(r[3]),
                      idem_key=r[4], created_at=datetime.fromisoformat(r[5])) for r in rows]

    async def fork(self, run_id: UUID, at_seq: int, agent_version: str,
                   overrides: dict[str, Any] | None = None) -> UUID:
        new_id = uuid4()
        overrides = overrides or {}
        with self._lock:
            row = self._db.execute("SELECT agent_name FROM runs WHERE run_id=?", (str(run_id),)).fetchone()
            if row is None:
                raise KeyError(run_id)
            self._db.execute(
                "INSERT INTO runs(run_id,parent_run_id,forked_at_seq,agent_name,agent_version,status,created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (str(new_id), str(run_id), at_seq, row[0], agent_version, "running",
                 datetime.now(timezone.utc).isoformat()))
            self._db.execute(
                "INSERT INTO events(run_id,seq,type,payload,idem_key,created_at)"
                " SELECT ?,seq,type,payload,idem_key,created_at FROM events WHERE run_id=? AND seq<=?",
                (str(new_id), str(run_id), at_seq))
            if "system_prompt" in overrides or "model" in overrides:
                r = self._db.execute(
                    "SELECT payload FROM events WHERE run_id=? AND type='run.started'", (str(new_id),)).fetchone()
                if r is not None:
                    payload = json.loads(r[0])
                    for k in ("system_prompt", "model"):
                        if k in overrides:
                            payload[k] = overrides[k]
                    self._db.execute(
                        "UPDATE events SET payload=? WHERE run_id=? AND type='run.started'",
                        (json.dumps(payload, ensure_ascii=False), str(new_id)))
            self._db.commit()
        return new_id

    async def get_run(self, run_id: UUID) -> RunRecord | None:
        with self._lock:
            r = self._db.execute(
                "SELECT run_id,parent_run_id,forked_at_seq,agent_name,agent_version,status,created_at"
                " FROM runs WHERE run_id=?", (str(run_id),)).fetchone()
        if r is None:
            return None
        return RunRecord(run_id=UUID(r[0]), parent_run_id=UUID(r[1]) if r[1] else None,
                         forked_at_seq=r[2], agent_name=r[3], agent_version=r[4], status=r[5],
                         created_at=datetime.fromisoformat(r[6]))

    async def list_runs(self, limit: int = 20) -> list[RunRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id,parent_run_id,forked_at_seq,agent_name,agent_version,status,created_at"
                " FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [RunRecord(run_id=UUID(r[0]), parent_run_id=UUID(r[1]) if r[1] else None,
                          forked_at_seq=r[2], agent_name=r[3], agent_version=r[4], status=r[5],
                          created_at=datetime.fromisoformat(r[6])) for r in rows]

    def close(self) -> None:
        self._db.close()
