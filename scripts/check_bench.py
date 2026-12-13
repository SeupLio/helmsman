"""基准登记表校验：数据文件与评分代码的哈希必须与 bench/registry.yaml 一致。

用法：
    python scripts/check_bench.py                 # 校验
    python scripts/check_bench.py --json          # 机器可读输出（给 gate 用）

设计意图（对应评测方案 v3 §4）：对外披露的数字必须锁定数据版本与评分代码；
任何文件被改动或缺失都会让校验失败，避免“悄悄换测试集/改评分器”。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "bench" / "registry.yaml"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(registry_path: pathlib.Path) -> dict[str, Any]:
    reg = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    ok_all = True
    for name, spec in (reg.get("benchmarks") or {}).items():
        checks: list[dict[str, Any]] = []
        data_dir = pathlib.Path(spec["data_dir"]) if spec.get("data_dir") else None
        for f in spec.get("files") or []:
            p = (data_dir / f["path"]) if data_dir else pathlib.Path(f["path"])
            if not p.exists():
                checks.append({"file": str(p), "ok": False, "reason": "missing"})
                ok_all = False
                continue
            digest = _sha256(p)
            good = digest == f["sha256"]
            ok_all = ok_all and good
            checks.append({"file": str(p), "ok": good,
                           "reason": "ok" if good else f"sha256 {digest[:12]}… != {f['sha256'][:12]}…"})
        if spec.get("file"):
            p = pathlib.Path(spec["file"])
            if not p.exists():
                checks.append({"file": str(p), "ok": False, "reason": "missing"})
                ok_all = False
            else:
                good = _sha256(p) == spec["sha256"]
                ok_all = ok_all and good
                checks.append({"file": str(p), "ok": good,
                               "reason": "ok" if good else "sha256 mismatch"})
        scoring = spec.get("scoring") or {}
        if scoring.get("module"):
            p = ROOT / scoring["module"]
            if not p.exists():
                checks.append({"file": str(p), "ok": False, "reason": "missing"})
                ok_all = False
            else:
                good = _sha256(p) == scoring["sha256"]
                ok_all = ok_all and good
                checks.append({"file": scoring["module"], "ok": good,
                               "reason": "ok" if good else "评分代码已改动，需要重新登记并重跑基线"})
        results.append({"benchmark": name, "tier": spec.get("tier"), "checks": checks})
    return {"ok": ok_all, "benchmarks": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    report = check(pathlib.Path(a.registry))
    if a.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for b in report["benchmarks"]:
            bad = [c for c in b["checks"] if not c["ok"]]
            mark = "OK " if not bad else "FAIL"
            print(f"[{mark}] {b['benchmark']} ({b['tier']}) — {len(b['checks']) - len(bad)}/{len(b['checks'])} 项通过")
            for c in bad:
                print(f"       {c['file']}: {c['reason']}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
