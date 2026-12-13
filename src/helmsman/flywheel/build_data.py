"""数据飞轮：把 ShopSim 运行轨迹变成 SFT / DPO 数据。

原则：
- SFT 只用**成功**轨迹（客观检查器判定），失败轨迹不进 SFT；
- DPO 用同一任务的“成功 vs 失败”配成偏好对；
- 去重（同一任务只保留一条最优轨迹）+ 去泄漏（任务 ID 与验证/保留集无交集）；
- 输出带来源追溯：run_id、task_id、检查器结果。
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass
class Sample:
    task_id: str
    run_id: str
    messages: list[dict[str, Any]]
    success: bool
    n_turns: int

    def to_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "run_id": self.run_id, "success": self.success,
                "n_turns": self.n_turns, "messages": self.messages}


def _load_events(db: str | pathlib.Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT run_id, seq, type, payload, idem_key FROM events ORDER BY run_id, seq").fetchall()
    conn.close()
    return [{"run_id": r["run_id"], "seq": r["seq"], "type": r["type"],
             "payload": json.loads(r["payload"]), "idem_key": r["idem_key"]} for r in rows]


def trajectory_to_messages(events: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for e in events:
        t, p = e["type"], e["payload"]
        if t == "run.started":
            msgs.append({"role": "user", "content": p.get("task", "")})
        elif t == "llm.completed":
            r = p.get("response") or {}
            m: dict[str, Any] = {"role": "assistant", "content": r.get("content")}
            if r.get("tool_calls"):
                m["tool_calls"] = [{"id": c.get("id"), "type": "function",
                                    "function": {"name": c.get("name"),
                                                 "arguments": json.dumps(c.get("arguments") or {},
                                                                         ensure_ascii=False)}} for c in r["tool_calls"]]
            msgs.append(m)
        elif t in ("tool.completed", "tool.failed"):
            content = p.get("content") if t == "tool.completed" else f"ERROR: {p.get('error')}"
            msgs.append({"role": "tool", "tool_call_id": p.get("call_id", ""), "content": str(content)})
    return msgs


def build_from_eval_dir(eval_dir: str | pathlib.Path, results_jsonl: str | pathlib.Path,
                        system_prompt: str, out_dir: str | pathlib.Path,
                        exclude_task_ids: set[str] | None = None,
                        exclude_text: str = "") -> dict[str, Any]:
    """eval_dir 里是每次评测产生的 SQLite 事件库；results_jsonl 是逐条结果（含 task_id/run_id/success）。

    `exclude_text` 传验证/保留集的题面文本，用于报告 n-gram 重叠（只做告警，不做过滤）。
    """
    eval_dir = pathlib.Path(eval_dir)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exclude_task_ids = exclude_task_ids or set()
    rows = [json.loads(line) for line in pathlib.Path(results_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_run = {r["run_id"]: r for r in rows}
    samples: list[Sample] = []
    orphan_dbs = 0
    for db in eval_dir.glob("*.db"):
        events = _load_events(db)
        if not events:
            continue
        run_id = events[0]["run_id"]
        meta = by_run.get(run_id)
        if meta is None:
            # 事件库里可能有多次评测的残留：按 run_id 关联，关联不上就跳过并计数
            orphan_dbs += 1
            continue
        if meta["task_id"] in exclude_task_ids:
            continue
        msgs = trajectory_to_messages(events, system_prompt)
        samples.append(Sample(task_id=meta["task_id"], run_id=run_id, messages=msgs,
                              success=bool(meta["success"]), n_turns=sum(1 for m in msgs if m["role"] == "assistant")))
    # 去重：同一任务保留成功且轮数最少的轨迹；没有成功就保留一条失败轨迹（仅用于 DPO rejected）
    best: dict[str, Sample] = {}
    for s in samples:
        cur = best.get(s.task_id)
        if cur is None or (s.success, -s.n_turns) > (cur.success, -cur.n_turns):
            best[s.task_id] = s
    deduped = list(best.values())
    sft = [s for s in deduped if s.success]
    # DPO：同任务成功/失败配对
    failures: dict[str, Sample] = {}
    for s in samples:
        if not s.success:
            failures.setdefault(s.task_id, s)
    dpo = []
    for s in deduped:
        if s.success and s.task_id in failures:
            dpo.append({"task_id": s.task_id, "prompt": s.messages[:-1],
                        "chosen": s.messages[-1], "rejected": failures[s.task_id].messages[-1]})
    # 文本 n-gram 重叠（训练 vs 验证/保留题面）——用于报告泄漏风险
    train_text = " ".join(str(m.get("content") or "") for s in sft for m in s.messages)
    eval_text = exclude_text
    grams = lambda text, n=8: {text[i:i + n] for i in range(max(0, len(text) - n + 1))}  # noqa: E731
    overlap = len(grams(train_text) & grams(eval_text)) / max(len(grams(eval_text)), 1) if eval_text else 0.0
    report = {"n_traces": len(samples), "n_dedup": len(deduped), "n_sft": len(sft), "n_dpo": len(dpo),
              "excluded_task_ids": len(exclude_task_ids), "ngram_overlap_with_excluded": round(overlap, 4),
              "orphan_event_dbs": orphan_dbs,
              "task_ids": sorted({s.task_id for s in deduped})}
    (out / "sft.jsonl").write_text("\n".join(json.dumps({"messages": s.messages, "task_id": s.task_id,
                                                         "run_id": s.run_id}, ensure_ascii=False)
                                            for s in sft), encoding="utf-8")
    (out / "dpo.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dpo), encoding="utf-8")
    (out / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def leakage_check(sft_path: str | pathlib.Path, forbidden_task_ids: set[str],
                  val_tasks_path: str | pathlib.Path | None = None) -> dict[str, Any]:
    rows = [json.loads(line) for line in pathlib.Path(sft_path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = {r.get("task_id") for r in rows}
    forbidden = set(forbidden_task_ids)
    if val_tasks_path and pathlib.Path(val_tasks_path).exists():
        for line in pathlib.Path(val_tasks_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden.add(json.loads(line)["id"])
    leaked = sorted(ids & forbidden)
    return {"n_samples": len(rows), "n_task_ids": len(ids), "leaked_task_ids": leaked,
            "ok": not leaked}
