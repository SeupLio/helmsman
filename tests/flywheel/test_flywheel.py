"""数据飞轮测试：轨迹转 SFT/DPO、去重、去泄漏。"""
from __future__ import annotations

import json
import pathlib

from helmsman.flywheel.build_data import build_from_eval_dir, leakage_check

SYS = "你是客服"


def _write_events(db: pathlib.Path, run_id: str, lines: list[tuple[str, dict]], task: str) -> None:
    import sqlite3

    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE events (run_id TEXT, seq INTEGER, type TEXT, payload TEXT, idem_key TEXT)")
    rows = [("run.started", {"task": task})] + lines
    for i, (t, p) in enumerate(rows):
        conn.execute("INSERT INTO events VALUES (?,?,?,?,?)", (run_id, i, t, json.dumps(p), None))
    conn.commit()
    conn.close()


def test_build_sft_dpo_and_leakage(tmp_path: pathlib.Path) -> None:
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    ok_lines = [
        ("llm.completed", {"response": {"content": None, "tool_calls": [
            {"id": "c1", "name": "order.query", "arguments": {"order_id": "O1"}}]}}),
        ("tool.completed", {"call_id": "c1", "content": "订单 O1 已支付"}),
        ("llm.completed", {"response": {"content": "已为你取消订单 O1", "tool_calls": []}}),
    ]
    bad_lines = [
        ("llm.completed", {"response": {"content": "直接退款完成", "tool_calls": []}}),
    ]
    _write_events(eval_dir / "train_0001_a.db", "r1", ok_lines, "取消订单 O1")
    _write_events(eval_dir / "train_0001_b.db", "r2", bad_lines, "取消订单 O1")
    _write_events(eval_dir / "train_0002_c.db", "r3", ok_lines, "查询订单 O1")
    rows = [
        {"run_id": "r1", "task_id": "train_0001", "success": True},
        {"run_id": "r2", "task_id": "train_0001", "success": False},
        {"run_id": "r3", "task_id": "train_0002", "success": True},
    ]
    res = tmp_path / "results.jsonl"
    res.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    report = build_from_eval_dir(eval_dir, res, SYS, tmp_path / "out", exclude_task_ids={"val_0001"})
    assert report["n_sft"] == 2
    assert report["n_dpo"] == 1
    sft = [json.loads(line) for line in (tmp_path / "out" / "sft.jsonl").read_text().splitlines()]
    assert sft[0]["messages"][0]["role"] == "system"
    assert any(m["role"] == "tool" for m in sft[0]["messages"])
    dpo = [json.loads(line) for line in (tmp_path / "out" / "dpo.jsonl").read_text().splitlines()]
    assert dpo[0]["chosen"]["content"] and dpo[0]["rejected"]["content"]
    leak = leakage_check(tmp_path / "out" / "sft.jsonl", {"val_0001", "holdout_0001"})
    assert leak["ok"]


def test_leakage_check_detects_forbidden(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "sft.jsonl"
    p.write_text(json.dumps({"messages": [], "task_id": "val_0007"}) + "\n", encoding="utf-8")
    report = leakage_check(p, {"val_0007"})
    assert not report["ok"]
    assert report["leaked_task_ids"] == ["val_0007"]
