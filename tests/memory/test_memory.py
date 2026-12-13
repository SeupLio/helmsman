"""记忆测试：50 条跨会话事实召回、冲突更新保留历史、遗忘、情景记忆。"""
from __future__ import annotations

import pathlib
import time

from helmsman.memory.store import MemoryStore, build_memory_block


def make_store(tmp_path: pathlib.Path) -> MemoryStore:
    return MemoryStore(tmp_path / "m.db", capacity=1000)


def test_fifty_fact_recall(tmp_path: pathlib.Path) -> None:
    s = make_store(tmp_path)
    facts = []
    for i in range(50):
        mid = f"M{1000 + i}"
        pred = ["退款上限", "会员等级", "常用地址", "积分余额", "偏好配送"][i % 5]
        obj = [f"{100 + i} 元", "gold", f"北京市朝阳区某路 {i} 号", f"{i * 10} 分", "次日达"][i % 5]
        s.write_fact(mid, pred, obj)
        facts.append((mid, pred, f"{mid} 的 {pred} 是 {obj}"))
    hits = 0
    for mid, pred, expected in facts:
        res = s.query(f"{mid} {pred}", top_k=3)
        if any(expected in h.text for h in res):
            hits += 1
    recall = hits / len(facts)
    assert recall >= 0.9, f"50 条事实 recall@3 = {recall:.2f}，低于 0.9"
    block = build_memory_block(s.query("M1003 退款上限", top_k=2))
    assert "长期记忆" in block
    s.close()


def test_conflict_update_keeps_history(tmp_path: pathlib.Path) -> None:
    s = make_store(tmp_path)
    t0 = time.time()
    r1 = s.write_fact("M2001", "会员等级", "gold", now=t0)
    r2 = s.write_fact("M2001", "会员等级", "silver", now=t0 + 10)
    assert r1["id"] != r2["id"]
    assert r2["superseded"] == r1["id"]
    cur = s.query("M2001 会员等级", top_k=1)[0]
    assert "silver" in cur.text
    hist = s.history("M2001", "会员等级")
    assert len(hist) == 2 and hist[0]["valid_to"] is not None
    assert hist[1]["valid_to"] is None
    s.close()


def test_forgetting_bounds_capacity(tmp_path: pathlib.Path) -> None:
    s = MemoryStore(tmp_path / "m2.db", capacity=20)
    now = time.time()
    for i in range(40):
        s.write_fact(f"OLD{i}", "备注", "过期事实", importance=0.1, now=now - 86400 * 90)
    # 人为把旧事实标记为历史，触发遗忘路径
    s.conn.execute("UPDATE memory SET valid_to=?", (now,))
    s.conn.commit()
    s.write_fact("NEW", "备注", "新事实", now=now)
    assert s.count() <= 22
    s.close()


def test_episodic_memory_retrieval(tmp_path: pathlib.Path) -> None:
    s = make_store(tmp_path)
    s.write_episode("sess1", "用户退货原因是不喜欢颜色，已退款 199 元，扣回 199 积分")
    s.write_episode("sess2", "用户咨询发票开具，已转人工")
    res = s.query("退款 积分", top_k=1, tiers=("episodic",))
    assert "退款" in res[0].text
    s.close()


def test_empty_query_is_safe(tmp_path: pathlib.Path) -> None:
    s = make_store(tmp_path)
    assert s.query("任意", top_k=3) == []
    s.close()
