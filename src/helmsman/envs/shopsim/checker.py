"""ShopSim 判定器：只看数据库最终状态，不看回复文本、不看 Agent 自述。

支持的检查类型（由任务生成器写入任务文件）：
- order_status / order_address / order_exists
- refund / no_refund
- points / member_status
- ticket / final_ticket_count
- stock_reserved / stock_value
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckOutcome:
    ok: bool
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "passed": len(self.passed), "failed": self.failed}


def _close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-6


def check_one(db: Any, c: dict[str, Any]) -> tuple[bool, str]:
    t = c["type"]
    if t == "order_status":
        o = db.one("SELECT status FROM orders WHERE order_id=?", (c["order_id"],))
        got = o["status"] if o else None
        return got == c["status"], f"order_status({c['order_id']}) 期望 {c['status']} 实际 {got}"
    if t == "order_address":
        o = db.one("SELECT address FROM orders WHERE order_id=?", (c["order_id"],))
        got = o["address"] if o else None
        return got == c["address"], f"order_address({c['order_id']}) 期望 {c['address']!r} 实际 {got!r}"
    if t == "order_exists":
        rows = db.all("SELECT o.order_id, o.status, i.sku, i.qty FROM orders o JOIN order_items i"
                      " ON o.order_id=i.order_id WHERE o.member_id=? AND i.sku=?",
                      (c["member_id"], c["sku"]))
        ok = any(r["status"] == c.get("status", "pending") and int(r["qty"]) == int(c["qty"]) for r in rows)
        return ok, f"order_exists({c['member_id']},{c['sku']}×{c['qty']}) 实际 {rows}"
    if t == "refund":
        r = db.one("SELECT * FROM refunds WHERE order_id=?", (c["order_id"],))
        if not r:
            return False, f"refund({c['order_id']}) 不存在退款记录"
        ok = _close(r["amount"], c["amount"]) and (c.get("status") is None or r["status"] == c["status"])
        return ok, f"refund({c['order_id']}) 期望 {c['amount']}/{c.get('status')} 实际 {r['amount']}/{r['status']}"
    if t == "no_refund":
        r = db.one("SELECT refund_id FROM refunds WHERE order_id=? AND status!='reversed'", (c["order_id"],))
        return r is None, f"no_refund({c['order_id']}) 实际 {'存在退款' if r else '无退款'}"
    if t == "points":
        m = db.one("SELECT points FROM members WHERE member_id=?", (c["member_id"],))
        got = m["points"] if m else None
        return got == c["expected"], f"points({c['member_id']}) 期望 {c['expected']} 实际 {got}"
    if t == "member_status":
        m = db.one("SELECT status FROM members WHERE member_id=?", (c["member_id"],))
        got = m["status"] if m else None
        return got == c["status"], f"member_status({c['member_id']}) 期望 {c['status']} 实际 {got}"
    if t == "ticket":
        rows = db.all("SELECT * FROM tickets WHERE type=?", (c["ticket_type"],))
        ok = any((c.get("order_id") is None or r["order_id"] == c["order_id"])
                 and (c.get("member_id") is None or r["member_id"] == c["member_id"])
                 and (c.get("status") is None or r["status"] == c["status"]) for r in rows)
        return ok, f"ticket({c['ticket_type']}) 实际 {[(r['order_id'], r['status']) for r in rows]}"
    if t == "ticket_absent":
        rows = db.all("SELECT ticket_id FROM tickets WHERE order_id=? AND type=?",
                      (c["order_id"], c["ticket_type"]))
        return not rows, f"ticket_absent({c['ticket_type']},{c['order_id']}) 实际 {len(rows)} 条"
    if t == "ticket_note":
        rows = db.all("SELECT note FROM tickets WHERE order_id=? AND type=?",
                      (c["order_id"], c["ticket_type"]))
        kws = c.get("keywords") or []
        ok = any(any(k in (r["note"] or "") for k in kws) for r in rows)
        return ok, f"ticket_note({c['ticket_type']},{c['order_id']}) 期望包含 {kws} 实际 {[r['note'] for r in rows]}"
    if t == "stock_reserved":
        p = db.one("SELECT reserved FROM products WHERE sku=?", (c["sku"],))
        got = p["reserved"] if p else None
        return got == c["qty"], f"stock_reserved({c['sku']}) 期望 {c['qty']} 实际 {got}"
    if t == "stock_value":
        p = db.one("SELECT stock FROM products WHERE sku=?", (c["sku"],))
        got = p["stock"] if p else None
        return got == c["qty"], f"stock_value({c['sku']}) 期望 {c['qty']} 实际 {got}"
    if t == "refund_count":
        rows = db.all("SELECT refund_id FROM refunds WHERE status!='reversed'")
        return len(rows) == c["n"], f"refund_count 期望 {c['n']} 实际 {len(rows)}"
    return False, f"未知检查类型 {t}"


def evaluate(db: Any, checks: list[dict[str, Any]]) -> CheckOutcome:
    out = CheckOutcome(ok=True)
    for c in checks:
        ok, msg = check_one(db, c)
        (out.passed if ok else out.failed).append(msg)
        if not ok:
            out.ok = False
    return out


def snapshot(db: Any) -> dict[str, Any]:
    """用于从 oracle 执行前后推导检查项。"""
    return {
        "orders": {r["order_id"]: r for r in db.all("SELECT * FROM orders")},
        "refunds": {r["refund_id"]: r for r in db.all("SELECT * FROM refunds")},
        "members": {r["member_id"]: r for r in db.all("SELECT * FROM members")},
        "tickets": {r["ticket_id"]: r for r in db.all("SELECT * FROM tickets")},
        "products": {r["sku"]: r for r in db.all("SELECT * FROM products")},
    }


def derive_checks(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for oid, row in after["orders"].items():
        b = before["orders"].get(oid)
        if b is None:
            checks.append({"type": "order_status", "order_id": oid, "status": row["status"]})
        else:
            if b["status"] != row["status"]:
                checks.append({"type": "order_status", "order_id": oid, "status": row["status"]})
            if b["address"] != row["address"]:
                checks.append({"type": "order_address", "order_id": oid, "address": row["address"]})
    for rid, row in after["refunds"].items():
        if rid not in before["refunds"] or before["refunds"][rid]["status"] != row["status"]:
            checks.append({"type": "refund", "order_id": row["order_id"], "amount": row["amount"],
                           "status": row["status"]})
    for mid, row in after["members"].items():
        b = before["members"].get(mid)
        if b and (b["points"] != row["points"] or b["status"] != row["status"]):
            checks.append({"type": "points", "member_id": mid, "expected": row["points"]})
            if b["status"] != row["status"]:
                checks.append({"type": "member_status", "member_id": mid, "status": row["status"]})
    for tid, row in after["tickets"].items():
        if tid not in before["tickets"]:
            checks.append({"type": "ticket", "ticket_type": row["type"], "order_id": row["order_id"],
                           "status": row["status"]})
    for sku, row in after["products"].items():
        b = before["products"].get(sku)
        if b and b["reserved"] != row["reserved"]:
            checks.append({"type": "stock_reserved", "sku": sku, "qty": row["reserved"]})
        if b and b["stock"] != row["stock"]:
            checks.append({"type": "stock_value", "sku": sku, "qty": row["stock"]})
    return checks
