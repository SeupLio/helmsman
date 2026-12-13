"""进程级崩溃注入实验（E1 quick）：在随机事件边界 SIGKILL 子进程，再 resume。

指标（与 gates/H1a.yaml 的键名一致）：
- final_success_rate：所有注入点恢复后最终完成的比例，要求 = 1.0
- max_side_effects_per_key：任一幂等键对应的真实副作用次数上限，要求 <= 1
- duplicate_effects：出现重复副作用的键数量
- in_tool_crash_success：在“工具已产生副作用、完成事件未写入”处崩溃后的恢复成功率
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from helmsman.core.state import fold  # noqa: E402
from helmsman.core.store import SQLiteEventStore  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402
from tests.support import EffectLedger  # noqa: E402


def run_worker(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "crash_worker.py"), *args],
                          capture_output=True, text=True, env=env, timeout=120)


async def status_of(db: str, run_id: str) -> str:
    store = SQLiteEventStore(db)
    events = await store.load(__import__("uuid").UUID(run_id))
    return fold(events).status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/E1/quick.json")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT}"

    # 先跑一次无故障，记录总事件数，用于抽取事件边界
    with tempfile.TemporaryDirectory() as td:
        db, ledger = os.path.join(td, "e.db"), os.path.join(td, "l.json")
        p = run_worker(["--db", db, "--ledger", ledger], env)
        if p.returncode != 0:
            raise SystemExit(f"baseline run failed: {p.stderr[-2000:]}")
        run_id = p.stdout.strip().split()[-1]
        import asyncio

        events = asyncio.run(SQLiteEventStore(db).load(__import__("uuid").UUID(run_id)))
        total_events = len(events)

    max_seq = max(1, total_events - 1)
    boundaries = sorted(rng.sample(range(1, max_seq + 1), min(a.boundaries, max_seq)))
    results: list[dict] = []
    for i, seq in enumerate(boundaries):
        with tempfile.TemporaryDirectory() as td:
            db, ledger = os.path.join(td, "e.db"), os.path.join(td, "l.json")
            t0 = time.perf_counter()
            p = run_worker(["--db", db, "--ledger", ledger, "--crash-seq", str(seq)], env)
            killed = p.returncode in (137, -9, 137 % 256)
            if not killed:
                results.append({"seq": seq, "killed": False, "recovered": False,
                                "stderr": (p.stderr or p.stdout)[-500:]})
                continue
            store = SQLiteEventStore(db)
            runs = asyncio.run(store.list_runs(1))
            rid = str(runs[0].run_id)
            r = run_worker(["--db", db, "--ledger", ledger, "--resume", rid], env)
            status = asyncio.run(status_of(db, rid))
            lgr = EffectLedger(ledger)
            results.append({"seq": seq, "killed": True, "recovered": status == "completed",
                            "status": status, "effects": lgr.total_effects(),
                            "max_effects_per_key": lgr.max_effects_per_key(),
                            "resume_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "resume_rc": r.returncode})

    ok = [r for r in results if r.get("recovered")]
    success_rate = len(ok) / len(results) if results else 0.0
    max_effects = max([r.get("max_effects_per_key", 0) for r in results], default=0)

    # 最坏点：工具已经产生副作用，但完成事件尚未写入时进程被杀
    in_tool: list[dict] = []
    for tool in ("idem_write", "reserve_stock"):
        with tempfile.TemporaryDirectory() as td:
            db, ledger = os.path.join(td, "e.db"), os.path.join(td, "l.json")
            env2 = dict(env)
            env2["HELM_CRASH_AFTER_EFFECT"] = tool
            p = run_worker(["--db", db, "--ledger", ledger], env2)
            if p.returncode not in (137, -9):
                in_tool.append({"tool": tool, "killed": False})
                continue
            store = SQLiteEventStore(db)
            runs = asyncio.run(store.list_runs(1))
            rid = str(runs[0].run_id)
            env2.pop("HELM_CRASH_AFTER_EFFECT")
            run_worker(["--db", db, "--ledger", ledger, "--resume", rid], env2)
            status = asyncio.run(status_of(db, rid))
            lgr = EffectLedger(ledger)
            in_tool.append({"tool": tool, "killed": True, "recovered": status == "completed",
                            "status": status, "max_effects_per_key": lgr.max_effects_per_key(),
                            "effects": lgr.total_effects()})

    metrics = {
        "final_success_rate": success_rate,
        "max_side_effects_per_key": max(  # 含最坏点
            [max_effects] + [r.get("max_effects_per_key", 0) for r in in_tool]),
        "duplicate_effects": sum(1 for r in results if r.get("max_effects_per_key", 0) > 1),
        "boundaries": len(results),
        "recovered": len(ok),
        "in_tool_crash_success": sum(1 for r in in_tool if r.get("recovered")) / max(len(in_tool), 1),
        "results": results,
        "in_tool_results": in_tool,
        "total_events_baseline": total_events,
        "sampled_boundaries": boundaries,
    }
    config = {"boundaries": a.boundaries, "seed": a.seed, "scenario": "read+idem_write+compensable"}
    path = write_result(a.out, metrics, config, seed=a.seed, allow_dirty=True)
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("results", "in_tool_results", "sampled_boundaries")}, ensure_ascii=False))
    print(f"写入 {path}")


if __name__ == "__main__":
    main()
