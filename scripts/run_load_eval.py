"""E13：负载、并发与故障注入验证。

回答四个问题（对应评审意见“从设计正确到系统负载下有效”）：
1. 多 run 并发写入真实 Postgres 时，seq 是否连续、幂等约束是否成立；
2. 同一 run 并发写 / 同幂等键竞争时，是否恰好一个成功、其余得到 ConcurrencyError；
3. fold 耗时随事件数的增长关系（评估是否需要快照/增量折叠）；
4. 前缀路由在并发与热点会话下是否仍保持亲和与负载上界；
5. LLM 端点 5xx / 超时 / 4xx 时的重试与失败行为；数据库不可用时的错误处理。

用法（服务器上）：
    python scripts/run_load_eval.py --out experiments/E13/load.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import random
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import UUID, uuid4

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.core.events import Event, EventType, make_idem_key  # noqa: E402
from helmsman.core.state import fold  # noqa: E402
from helmsman.core.store import ConcurrencyError, PostgresEventStore, SQLiteEventStore  # noqa: E402
from helmsman.llm.gateway import LLMRequest, OpenAICompatClient  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402
from helmsman.serving.prefix_router import BoundedLoadRing  # noqa: E402


def _ev(run_id: UUID, seq: int, etype: EventType, payload: dict[str, Any],
        idem_key: str | None = None) -> Event:
    return Event(run_id=run_id, seq=seq, type=etype, payload=payload, idem_key=idem_key)


def make_events(run_id: UUID, n: int) -> list[Event]:
    """构造 n 条合法事件：run.started + 交替 step/llm.completed + run.completed。"""
    if n < 3:
        raise ValueError("n 至少为 3")
    events = [_ev(run_id, 0, EventType.RUN_STARTED, {
        "task": "load-eval", "model": "scripted", "agent_name": "load", "agent_version": "v0",
        "system_prompt": "s"})]
    seq = 1
    step = 0
    while seq < n - 1:
        step += 1
        if seq < n - 1:
            events.append(_ev(run_id, seq, EventType.STEP_STARTED, {"step": step}))
            seq += 1
        if seq < n - 1:
            events.append(_ev(run_id, seq, EventType.LLM_COMPLETED, {
                "call_index": step - 1, "step": step,
                "response": {"content": "x" * 40, "tool_calls": []},
                "usage": {"input_tokens": 10, "output_tokens": 2, "cached_tokens": 0},
                "cost": 0.0, "latency_ms": 1.0}))
            seq += 1
    events.append(_ev(run_id, n - 1, EventType.RUN_COMPLETED, {"final": "ok", "steps": step}))
    return events


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round((len(s) - 1) * p)))
    return s[idx]


def get_pg_dsn() -> tuple[str, Any]:
    dsn = os.environ.get("HELM_TEST_DSN")
    if dsn:
        return dsn, None
    import pgserver

    data = pathlib.Path(os.environ.get("HELM_LOAD_PGDATA", "/tmp/helmsman_load_pgdata"))
    data.mkdir(parents=True, exist_ok=True)
    srv = pgserver.get_server(str(data), cleanup_mode=None)
    srv.psql("SELECT 1;")
    return srv.get_uri(), srv


async def pg_concurrency(store: PostgresEventStore) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1) 16 个独立 run 并发写入（每个 run 20 条事件，一次 append）
    n_runs, per_run = 16, 20
    run_ids = [uuid4() for _ in range(n_runs)]
    for rid in run_ids:
        await store.create_run(rid, "load", "v0")
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[store.append(rid, 0, make_events(rid, per_run)) for rid in run_ids],
        return_exceptions=True,
    )
    wall = time.perf_counter() - t0
    ok = sum(1 for r in results if not isinstance(r, Exception))
    errors = [repr(r) for r in results if isinstance(r, Exception)]
    loaded_all = [await store.load(rid) for rid in run_ids]
    lengths = [len(evs) for evs in loaded_all]
    contiguous = all(
        [e.seq for e in evs] == list(range(per_run)) for evs in loaded_all)
    out["concurrent_distinct_runs"] = {
        "writers": n_runs, "events_per_run": per_run, "total_events": n_runs * per_run,
        "ok_runs": ok, "errors": errors[:3], "all_seq_contiguous": contiguous,
        "loaded_lengths_ok": all(x == per_run for x in lengths),
        "wall_s": round(wall, 4),
        "throughput_events_s": round((n_runs * per_run) / wall, 1) if wall > 0 else 0.0,
    }

    # 2) 同一 run 并发抢写 seq=0：恰好 1 个成功
    rid = uuid4()
    await store.create_run(rid, "load", "v0")
    racers = 8
    res = await asyncio.gather(*[
        store.append(rid, 0, [_ev(rid, 0, EventType.STEP_STARTED, {"step": 1})])
        for _ in range(racers)
    ], return_exceptions=True)
    succ = sum(1 for r in res if not isinstance(r, Exception))
    conflicts = sum(1 for r in res if isinstance(r, ConcurrencyError))
    out["same_run_race"] = {
        "writers": racers, "successes": succ, "concurrency_errors": conflicts,
        "other_errors": [repr(r) for r in res if isinstance(r, Exception) and not isinstance(r, ConcurrencyError)][:3],
        "stored_events": len(await store.load(rid)),
    }

    # 3) 同幂等键竞争：8 个写者写同一条 tool.completed，恰好 1 条落库
    rid2 = uuid4()
    await store.create_run(rid2, "load", "v0")
    await store.append(rid2, 0, [_ev(rid2, 0, EventType.RUN_STARTED, {
        "task": "t", "model": "m", "agent_name": "a", "agent_version": "v0", "system_prompt": ""})])
    args = {"order_id": "O1", "amount": 10}
    key = make_idem_key(rid2, 1, 0, "order.refund", args)
    ev = _ev(rid2, 1, EventType.TOOL_COMPLETED, {
        "call_id": "c1", "name": "order.refund", "content": "ok", "result": {"ok": True}}, idem_key=key)
    res2 = await asyncio.gather(*[store.append(rid2, 1, [ev]) for _ in range(racers)], return_exceptions=True)
    loaded2 = await store.load(rid2)
    out["idempotency_race"] = {
        "writers": racers,
        "successes": sum(1 for r in res2 if not isinstance(r, Exception)),
        "concurrency_errors": sum(1 for r in res2 if isinstance(r, ConcurrencyError)),
        "stored_events": len(loaded2),
        "idem_rows": sum(1 for e in loaded2 if e.idem_key == key),
    }

    # 4) 同一 run 多写者逐条追加 + 冲突重试：4 写者各 25 条，最终 100 条且 seq 连续
    rid3 = uuid4()
    await store.create_run(rid3, "load", "v0")
    await store.append(rid3, 0, [_ev(rid3, 0, EventType.RUN_STARTED, {
        "task": "t", "model": "m", "agent_name": "a", "agent_version": "v0", "system_prompt": ""})])
    conflicts_counter = {"n": 0}
    lock = asyncio.Lock()

    async def writer(wid: int, count: int) -> None:
        for k in range(count):
            while True:
                events = await store.load(rid3)
                next_seq = events[-1].seq + 1
                try:
                    await store.append(rid3, next_seq, [
                        _ev(rid3, next_seq, EventType.CLOCK_TICK, {"value": float(wid * 1000 + k)})])
                    break
                except ConcurrencyError:
                    async with lock:
                        conflicts_counter["n"] += 1

    t0 = time.perf_counter()
    await asyncio.gather(*[writer(i, 25) for i in range(4)])
    wall3 = time.perf_counter() - t0
    events3 = await store.load(rid3)
    out["same_run_retry"] = {
        "writers": 4, "events_per_writer": 25, "conflicts_retried": conflicts_counter["n"],
        "final_events": len(events3),
        "seq_contiguous": [e.seq for e in events3] == list(range(len(events3))),
        "wall_s": round(wall3, 4),
        "throughput_events_s": round((len(events3) - 1) / wall3, 1) if wall3 > 0 else 0.0,
    }

    # 5) fold 延迟随事件数增长（内存 fold + Postgres load）
    fold_rows = []
    for n in (100, 500, 1000, 2000, 5000):
        ridf = uuid4()
        events = make_events(ridf, n)
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            st = fold(events)
            times.append((time.perf_counter() - t0) * 1000)
        assert st.status == "completed"
        fold_rows.append({"events": n, "repeats": 15, "p50_ms": round(statistics.median(times), 3),
                          "p95_ms": round(pct(times, 0.95), 3), "max_ms": round(max(times), 3)})
    # Postgres load 延迟（2000 条事件）
    ridl = uuid4()
    await store.create_run(ridl, "load", "v0")
    await store.append(ridl, 0, make_events(ridl, 2000))
    load_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        evs = await store.load(ridl)
        load_times.append((time.perf_counter() - t0) * 1000)
    assert len(evs) == 2000
    out["fold_latency"] = {
        "in_memory": fold_rows,
        "postgres_load_2000_events_ms": {
            "p50": round(statistics.median(load_times), 2), "p95": round(pct(load_times, 0.95), 2)},
    }

    # 6) 数据库不可用：错误必须显式抛出，不能假装成功
    t0 = time.perf_counter()
    db_error = None
    try:
        await asyncio.wait_for(
            PostgresEventStore.connect("postgresql://postgres:postgres@127.0.0.1:1/helmsman"), timeout=5)
    except Exception as e:
        db_error = f"{type(e).__name__}: {e}"
    out["db_unavailable"] = {
        "ok": db_error is None, "error": (db_error or "")[:200],
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    return out


async def sqlite_scope() -> dict[str, Any]:
    """SQLite：单进程并发（RLock 串行）+ 关闭后写入必须报错。"""
    s = SQLiteEventStore(":memory:")
    rid = uuid4()
    await s.create_run(rid, "load", "v0")
    await s.append(rid, 0, make_events(rid, 20))
    res = await asyncio.gather(*[
        s.append(rid, 20, [_ev(rid, 20 + i, EventType.CLOCK_TICK, {"value": float(i)})])
        for i in range(4)
    ], return_exceptions=True)
    s.close()
    closed_error = None
    try:
        await s.append(rid, 21, [_ev(rid, 21, EventType.CLOCK_TICK, {"value": 1.0})])
    except Exception as e:
        closed_error = type(e).__name__
    return {
        "same_run_race_same_process": {
            "writers": 4,
            "successes": sum(1 for r in res if not isinstance(r, Exception)),
            "errors": sum(1 for r in res if isinstance(r, Exception)),
        },
        "closed_store_error": closed_error,
        "scope": "单进程内 RLock 串行；跨进程并发请用 Postgres（SQLite 仅单测/本地开发）",
    }


def simulate_router(requests: int = 2000, sessions: int = 50, replicas: int = 4,
                    hot_share: float = 0.2, seed: int = 0) -> dict[str, Any]:
    """事件驱动模拟：每个请求有服务时长，按当前在途数选副本，比较三种策略。"""
    names = [f"r{i}" for i in range(replicas)]
    ring = BoundedLoadRing(names, c=1.25)
    pure = BoundedLoadRing(names, c=1000.0)
    session_keys = [f"session-{i:02d}" for i in range(sessions)]

    def run_policy(policy: str) -> dict[str, Any]:
        rng = random.Random(seed)
        loads = {r: 0 for r in names}
        max_load = {r: 0 for r in names}
        last_replica: dict[str, str] = {}
        cache_hits = 0
        repeat_visits = 0
        rr_idx = 0
        pending: list[tuple[float, str]] = []
        t = 0.0
        for i in range(requests):
            pending.sort()
            while pending and pending[0][0] <= t:
                _, r = pending.pop(0)
                loads[r] = max(0, loads[r] - 1)
            if rng.random() < hot_share:
                key = session_keys[0]
            else:
                key = session_keys[1 + (i % (sessions - 1))]
            if policy == "rr":
                target = names[rr_idx % replicas]
                rr_idx += 1
            elif policy == "ch":
                target = pure.pick(key, {r: 0 for r in names})
            else:
                target = ring.pick(key, loads)
            loads[target] += 1
            max_load[target] = max(max_load[target], loads[target])
            if key in last_replica:
                repeat_visits += 1
                if last_replica[key] == target:
                    cache_hits += 1
            last_replica[key] = target
            pending.append((t + rng.uniform(1.0, 3.0), target))
            t += 0.05
        return {
            "policy": policy,
            "requests": requests,
            "repeat_visits": repeat_visits,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / max(1, repeat_visits), 4),
            "max_inflight": max(max_load.values()),
            "mean_replica_max": round(sum(max_load.values()) / replicas, 2),
            "max_over_mean": round(max(max_load.values()) / max(1e-9, sum(max_load.values()) / replicas), 3),
            "per_replica_max": max_load,
        }

    return {
        "requests": requests, "sessions": sessions, "replicas": replicas,
        "hot_session_share": hot_share, "arrival_interval": 0.05,
        "policies": {p: run_policy(p) for p in ("rr", "ch", "bounded")},
    }


class _FaultHandler(BaseHTTPRequestHandler):
    mode = "ok"
    calls = 0
    lock = threading.Lock()

    def log_message(self, *args: Any) -> None:  # 静默
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        with _FaultHandler.lock:
            _FaultHandler.calls += 1
            n = _FaultHandler.calls
        mode = _FaultHandler.mode
        if mode == "retry_then_success":
            if n <= 2:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"upstream error")
                return
        elif mode == "always_500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"always 500")
            return
        elif mode == "timeout":
            time.sleep(0.4)
        elif mode == "bad_request":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"bad request")
            return
        body = json.dumps({
            "choices": [{"message": {"content": "ok", "tool_calls": None}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            "model": "fault-model",
        }).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


async def llm_faults() -> dict[str, Any]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FaultHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/v1"
    req = LLMRequest(model="fault-model", messages=[{"role": "user", "content": "hi"}])
    out: dict[str, Any] = {}
    try:
        for mode, retries, timeout in (
            ("retry_then_success", 4, 5.0), ("always_500", 2, 5.0),
            ("timeout", 2, 0.08), ("bad_request", 3, 5.0),
        ):
            _FaultHandler.mode = mode
            _FaultHandler.calls = 0
            c = OpenAICompatClient(base, timeout_s=timeout, max_retries=retries)
            t0 = time.perf_counter()
            err = None
            ok = False
            try:
                resp = await c.complete(req)
                ok = resp.content == "ok"
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:120]}"
            wall = time.perf_counter() - t0
            await c.close()
            out[mode] = {"ok": ok, "error": err, "server_calls": _FaultHandler.calls,
                         "client_network_calls": c.network_calls,
                         "max_retries": retries, "wall_s": round(wall, 3)}
    finally:
        server.shutdown()
        server.server_close()
    return out


async def main_async(args: argparse.Namespace) -> None:
    dsn, srv = get_pg_dsn()
    store = await PostgresEventStore.connect(dsn, min_size=2, max_size=12)
    t0 = time.perf_counter()
    try:
        pg = await pg_concurrency(store)
    finally:
        await store.close()
    sqlite = await sqlite_scope()
    router = simulate_router(requests=args.router_requests, sessions=50, replicas=4, hot_share=0.2,
                             seed=args.seed)
    faults = await llm_faults()
    wall = time.perf_counter() - t0
    metrics = {
        "postgres": pg,
        "sqlite": sqlite,
        "router": router,
        "llm_faults": faults,
        "wall_clock_s": round(wall, 2),
    }
    config = {
        "experiment": "E13_load_concurrency_faults",
        "postgres": "pgserver / HELM_TEST_DSN（真实 Postgres）",
        "concurrent_distinct_runs": {"writers": 16, "events_per_run": 20},
        "same_run_race": {"writers": 8},
        "same_run_retry": {"writers": 4, "events_per_writer": 25},
        "fold_sizes": [100, 500, 1000, 2000, 5000],
        "router": {"requests": args.router_requests, "sessions": 50, "replicas": 4, "hot_share": 0.2},
        "llm_faults": ["retry_then_success", "always_500", "timeout", "bad_request"],
    }
    path = write_result(args.out, metrics, config, seed=args.seed, allow_dirty=args.allow_dirty,
                        extra={"raw_log": ""})
    print(json.dumps({k: v for k, v in metrics.items() if k != "postgres"}, ensure_ascii=False, indent=2))
    print("== postgres ==")
    print(json.dumps(pg, ensure_ascii=False, indent=2))
    print("结果写入", path)
    if srv is not None:
        # pgserver 实例保留（cleanup_mode=None），便于复现；进程退出后数据仍在 /tmp/helmsman_load_pgdata
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/E13/load.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--router-requests", type=int, default=2000)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
