"""本地基础设施：up / down / health。

本环境没有 docker 权限（不在 docker 组），因此用等价替代：
- Postgres：pip 包 pgserver（真实 PostgreSQL 16 二进制），数据目录 runs/pgdata
- 观测台：src/helmsman/obs/server.py（trace viewer + dashboard + /metrics）
- MLflow：可用 `mlflow ui` 起（可选），实验血缘同时写 JSONL，保证离线可追溯
详见 docs/decisions/ADR-002。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PIDS = RUNS / "pids.json"
DSN_FILE = RUNS / "pg_dsn.txt"
OBS_PORT = int(os.environ.get("HELM_OBS_PORT", "8770"))


def _load_pids() -> dict[str, int]:
    return json.loads(PIDS.read_text()) if PIDS.exists() else {}


def _save_pids(d: dict[str, int]) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    PIDS.write_text(json.dumps(d))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def cmd_up() -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(RUNS / "tmp"))
    (RUNS / "tmp").mkdir(exist_ok=True)
    pids = _load_pids()
    # 1) Postgres
    import pgserver

    srv = pgserver.get_server(str(RUNS / "pgdata"), cleanup_mode=None)
    dsn = srv.get_uri()
    if dsn.startswith("postgresql://") and "postgresql+psycopg" in dsn:
        dsn = dsn.replace("postgresql+psycopg", "postgresql")
    DSN_FILE.write_text(dsn)
    print(f"[up] postgres ready: {dsn}")
    # 2) 观测台
    if not _port_open(OBS_PORT):
        log = (RUNS / "obs.log").open("a")
        p = subprocess.Popen([sys.executable, "-m", "helmsman.obs.server", "--port", str(OBS_PORT)],
                             stdout=log, stderr=log, cwd=ROOT,
                             env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        pids["obs"] = p.pid
        _save_pids(pids)
        for _ in range(40):
            if _port_open(OBS_PORT):
                break
            time.sleep(0.25)
    print(f"[up] observability: http://127.0.0.1:{OBS_PORT}")
    return 0


def cmd_down() -> int:
    pids = _load_pids()
    for name, pid in pids.items():
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"[down] stopped {name} ({pid})")
            except OSError:
                pass
    _save_pids({})
    return 0


def cmd_health() -> int:
    ok = True
    # Postgres
    try:
        import pgserver

        srv = pgserver.get_server(str(RUNS / "pgdata"), cleanup_mode=None)
        out = srv.psql("SELECT 1;")
        print(f"[health] postgres: ok ({out.strip().splitlines()[-1]})")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[health] postgres: FAIL {e}")
    # 观测台
    try:
        import httpx

        r = httpx.get(f"http://127.0.0.1:{OBS_PORT}/healthz", timeout=3)
        print(f"[health] observability: {r.status_code} {r.text[:80]}")
        ok = ok and r.status_code == 200
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[health] observability: FAIL {e}")
    # 网关二进制
    gw = ROOT / "bin" / "helm-gateway"
    print(f"[health] gateway binary: {'ok' if gw.exists() else 'missing（make go-build）'}")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["up", "down", "health"])
    a = ap.parse_args()
    sys.exit({"up": cmd_up, "down": cmd_down, "health": cmd_health}[a.cmd]())


if __name__ == "__main__":
    main()
