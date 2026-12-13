"""三层记忆：工作记忆 / 情景记忆 / 语义记忆。

- 工作记忆：当前 run 的消息窗口（由 RunState 提供，不单独持久化）。
- 情景记忆：压缩后的会话片段（session_id + 摘要 + 时间），按相似度与时间衰减检索。
- 语义记忆：事实三元组 (subject, predicate, object)，新值覆盖旧值但保留历史（valid_to），
  带访问计数与时间衰减的遗忘策略。

嵌入：默认使用确定性字符 n-gram 哈希向量（无需外部模型、可离线复现）；
设置 HELM_EMBEDDING=1 且安装 sentence-transformers 后可换成 bge-m3 等真实嵌入。
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

DIM = 256

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tier TEXT NOT NULL,
  session_id TEXT,
  subject TEXT,
  predicate TEXT,
  object TEXT,
  text TEXT NOT NULL,
  importance REAL NOT NULL DEFAULT 1.0,
  access_count INTEGER NOT NULL DEFAULT 0,
  last_access REAL NOT NULL,
  valid_from REAL NOT NULL,
  valid_to REAL,
  embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS memory_key ON memory(tier, subject, predicate);
"""


def embed(text: str) -> np.ndarray:
    """确定性字符 n-gram 哈希嵌入（中文按 1-2gram，英文按词）。"""
    vec = np.zeros(DIM, dtype=np.float32)
    s = text.lower()
    grams = [s[i:i + 2] for i in range(len(s) - 1)] + list(s.split())
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "big")
        idx = h % DIM
        sign = 1.0 if (h >> 31) & 1 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


@dataclass
class MemoryHit:
    id: int
    tier: str
    text: str
    score: float
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None


class MemoryStore:
    def __init__(self, path: str | pathlib.Path, capacity: int = 5000) -> None:
        self.path = str(path)
        pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.capacity = capacity

    def close(self) -> None:
        self.conn.close()

    # ---------------- 写入 ----------------
    def write_fact(self, subject: str, predicate: str, obj: str, text: str | None = None,
                   importance: float = 1.0, now: float | None = None) -> dict[str, Any]:
        now = now if now is not None else time.time()
        text = text or f"{subject} 的 {predicate} 是 {obj}"
        cur = self.conn.execute(
            "SELECT id, object FROM memory WHERE tier='semantic' AND subject=? AND predicate=? AND valid_to IS NULL",
            (subject, predicate))
        row = cur.fetchone()
        superseded = None
        if row is not None:
            if row["object"] == obj:
                self.conn.execute("UPDATE memory SET access_count=access_count+1, last_access=? WHERE id=?",
                                  (now, row["id"]))
                self.conn.commit()
                return {"id": row["id"], "updated": False, "superseded": None}
            superseded = row["id"]
            self.conn.execute("UPDATE memory SET valid_to=? WHERE id=?", (now, row["id"]))
        emb = embed(text).astype(np.float32).tobytes()
        cur = self.conn.execute(
            "INSERT INTO memory(tier,session_id,subject,predicate,object,text,importance,access_count,last_access,"
            "valid_from,valid_to,embedding) VALUES ('semantic',NULL,?,?,?,?,?,0,?,?,NULL,?)",
            (subject, predicate, obj, text, importance, now, now, emb))
        self.conn.commit()
        self._maybe_forget(now)
        return {"id": cur.lastrowid, "updated": True, "superseded": superseded}

    def write_episode(self, session_id: str, summary: str, importance: float = 1.0,
                      now: float | None = None) -> int:
        now = now if now is not None else time.time()
        emb = embed(summary).astype(np.float32).tobytes()
        cur = self.conn.execute(
            "INSERT INTO memory(tier,session_id,subject,predicate,object,text,importance,access_count,last_access,"
            "valid_from,valid_to,embedding) VALUES ('episodic',?,NULL,NULL,NULL,?,?,0,?,?,NULL,?)",
            (session_id, summary, importance, now, now, emb))
        self.conn.commit()
        return int(cur.lastrowid or 0)

    # ---------------- 检索 ----------------
    def query(self, text: str, top_k: int = 5, tiers: tuple[str, ...] = ("semantic", "episodic"),
              include_history: bool = False, now: float | None = None) -> list[MemoryHit]:
        now = now if now is not None else time.time()
        q = embed(text)
        sql = "SELECT * FROM memory WHERE tier IN (%s)" % ",".join("?" * len(tiers))
        params: list[Any] = list(tiers)
        if not include_history:
            sql += " AND valid_to IS NULL"
        rows = self.conn.execute(sql, params).fetchall()
        hits: list[MemoryHit] = []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            sim = float(np.dot(q, v))
            age_days = max(0.0, (now - r["last_access"]) / 86400)
            decay = math.exp(-age_days / 30.0)
            freq = 1.0 + 0.1 * math.log1p(r["access_count"])
            score = sim * decay * freq * (0.5 + 0.5 * r["importance"])
            hits.append(MemoryHit(id=r["id"], tier=r["tier"], text=r["text"], score=score,
                                  subject=r["subject"], predicate=r["predicate"], object=r["object"]))
        hits.sort(key=lambda h: h.score, reverse=True)
        top = hits[:top_k]
        for h in top:
            self.conn.execute("UPDATE memory SET access_count=access_count+1, last_access=? WHERE id=?",
                              (now, h.id))
        self.conn.commit()
        return top

    def history(self, subject: str, predicate: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM memory WHERE tier='semantic' AND subject=? AND predicate=? ORDER BY valid_from",
            (subject, predicate)).fetchall()
        return [{k: r[k] for k in ("id", "object", "text", "valid_from", "valid_to")} for r in rows]

    # ---------------- 遗忘 ----------------
    def _maybe_forget(self, now: float) -> None:
        n = self.conn.execute("SELECT COUNT(*) c FROM memory").fetchone()["c"]
        if n <= self.capacity:
            return
        rows = self.conn.execute("SELECT id, last_access, access_count, importance FROM memory"
                                 " WHERE valid_to IS NOT NULL").fetchall()
        scored = []
        for r in rows:
            age = max(0.0, (now - r["last_access"]) / 86400)
            scored.append((math.exp(-age / 30.0) * (1 + math.log1p(r["access_count"])) * r["importance"], r["id"]))
        scored.sort()
        for _, mid in scored[: max(1, n - self.capacity)]:
            self.conn.execute("DELETE FROM memory WHERE id=?", (mid,))
        self.conn.commit()

    def count(self, tier: str | None = None) -> int:
        if tier:
            return int(self.conn.execute("SELECT COUNT(*) c FROM memory WHERE tier=?", (tier,)).fetchone()["c"])
        return int(self.conn.execute("SELECT COUNT(*) c FROM memory").fetchone()["c"])


def build_memory_block(hits: list[MemoryHit]) -> str:
    if not hits:
        return ""
    lines = [f"- ({h.tier}) {h.text}" for h in hits]
    return "【长期记忆（按相关度检索，可能过时，冲突时以最新工具查询为准）】\n" + "\n".join(lines)


def memory_summary_path(workdir: pathlib.Path) -> pathlib.Path:
    return workdir / "memory.jsonl"
