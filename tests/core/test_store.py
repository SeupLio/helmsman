"""事件存储测试：真实 Postgres（集成）+ SQLite（单测）。

覆盖：append/load 往返、并发 append 冲突、幂等键唯一、fork 父子隔离、终态状态更新。
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from helmsman.core.events import Event, EventType
from helmsman.core.store import ConcurrencyError, PostgresEventStore, SQLiteEventStore

pytestmark = pytest.mark.integration


def ev(run_id: uuid.UUID, seq: int, t: EventType = EventType.STEP_STARTED,
       payload: dict | None = None, idem: str | None = None) -> Event:
    return Event(run_id=run_id, seq=seq, type=t, payload=payload or {"step": seq}, idem_key=idem)


async def test_append_and_load_roundtrip(store: PostgresEventStore) -> None:
    rid = uuid.uuid4()
    await store.create_run(rid, "agent", "v1")
    await store.append(rid, 0, [ev(rid, 0, EventType.RUN_STARTED, {"task": "t", "model": "m",
                                                                   "system_prompt": "s"})])
    await store.append(rid, 1, [ev(rid, 1), ev(rid, 2)])
    loaded = await store.load(rid)
    assert [e.seq for e in loaded] == [0, 1, 2]
    assert loaded[0].type == EventType.RUN_STARTED
    assert await store.load(rid, upto_seq=1) == loaded[:2]


async def test_concurrent_append_same_seq_conflicts(store: PostgresEventStore) -> None:
    rid = uuid.uuid4()
    await store.create_run(rid, "agent", "v1")
    await store.append(rid, 0, [ev(rid, 0)])

    async def writer() -> bool:
        try:
            await store.append(rid, 1, [ev(rid, 1)])
            return True
        except ConcurrencyError:
            return False

    results = await asyncio.gather(writer(), writer())
    assert sorted(results) == [False, True]
    assert len(await store.load(rid)) == 2


async def test_idempotency_key_unique(store: PostgresEventStore) -> None:
    rid = uuid.uuid4()
    await store.create_run(rid, "agent", "v1")
    await store.append(rid, 0, [ev(rid, 0, EventType.TOOL_COMPLETED, {"ok": True}, idem="abc")])
    with pytest.raises(ConcurrencyError):
        await store.append(rid, 1, [ev(rid, 1, EventType.TOOL_COMPLETED, {"ok": True}, idem="abc")])


async def test_terminal_event_updates_run_status(store: PostgresEventStore) -> None:
    rid = uuid.uuid4()
    await store.create_run(rid, "agent", "v1")
    await store.append(rid, 0, [ev(rid, 0, EventType.RUN_FAILED, {"reason": "x"})])
    run = await store.get_run(rid)
    assert run is not None and run.status == "failed"


async def test_fork_copies_prefix_and_isolates_children(store: PostgresEventStore) -> None:
    rid = uuid.uuid4()
    await store.create_run(rid, "agent", "v1")
    await store.append(rid, 0, [ev(rid, 0, EventType.RUN_STARTED,
                                   {"task": "t", "model": "m", "system_prompt": "old"})])
    await store.append(rid, 1, [ev(rid, 1), ev(rid, 2)])
    child = await store.fork(rid, at_seq=2, agent_version="v2", overrides={"system_prompt": "new"})
    child_events = await store.load(child)
    assert [e.seq for e in child_events] == [0, 1, 2]
    assert child_events[0].payload["system_prompt"] == "new"
    # 子 run 继续追加不影响父
    await store.append(child, 3, [ev(child, 3)])
    assert len(await store.load(rid)) == 3
    assert len(await store.load(child)) == 4
    run = await store.get_run(child)
    assert run is not None and run.parent_run_id == rid and run.forked_at_seq == 2
    assert run.agent_version == "v2"


async def test_fork_unknown_run_raises(store: PostgresEventStore) -> None:
    with pytest.raises(KeyError):
        await store.fork(uuid.uuid4(), 0, "v1")


# ---------------------------------------------------------------- SQLite 等价语义
async def test_sqlite_store_semantics(tmp_path) -> None:
    s = SQLiteEventStore(str(tmp_path / "x.db"))
    rid = uuid.uuid4()
    await s.create_run(rid, "agent", "v1")
    await s.append(rid, 0, [ev(rid, 0)])
    with pytest.raises(ConcurrencyError):
        await s.append(rid, 0, [ev(rid, 0)])
    await s.append(rid, 1, [ev(rid, 1, EventType.TOOL_COMPLETED, {"ok": True}, idem="k")])
    with pytest.raises(ConcurrencyError):
        await s.append(rid, 2, [ev(rid, 2, EventType.TOOL_COMPLETED, {"ok": True}, idem="k")])
    child = await s.fork(rid, 1, "v2")
    assert len(await s.load(child)) == 2
    s.close()
