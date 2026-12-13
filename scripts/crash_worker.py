"""崩溃注入子进程：在指定事件边界以 os._exit(137) 真实退出，模拟进程被杀。

用法：
  python scripts/crash_worker.py --db /tmp/x.db --ledger /tmp/ledger.json --crash-seq 5
  python scripts/crash_worker.py --db /tmp/x.db --ledger /tmp/ledger.json --resume <run_id>
"""
from __future__ import annotations

import argparse
import asyncio
import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from helmsman.core.store import SQLiteEventStore  # noqa: E402
from tests.support import STANDARD_CALLS, EffectLedger, build_kernel, scripted  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--crash-seq", type=int, default=None)
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()

    store = SQLiteEventStore(a.db)
    ledger = EffectLedger(a.ledger)
    kernel = build_kernel(store, ledger, scripted(STANDARD_CALLS),
                          crash_after_seq=a.crash_seq, crash_mode="exit")
    if a.resume:
        await kernel.resume(uuid.UUID(a.resume))
        runs = await store.list_runs(1)
        print(f"RESUMED {runs[0].run_id} {runs[0].status}")
        return
    run_id = await kernel.run("演示：查询订单 → 幂等写 → 预占库存", agent_name="crash-demo",
                              agent_version="v0", model="scripted", system_prompt="你是演示助手")
    print(f"RUN {run_id}")


if __name__ == "__main__":
    asyncio.run(main())
