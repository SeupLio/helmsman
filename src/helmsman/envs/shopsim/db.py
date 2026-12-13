"""ShopSim 数据库层：SQLite 后端，订单 / 商品 / 会员 / 退款 / 积分 / 工单 / 审计。

每个任务从确定性的 setup 数据构造一个全新数据库；检查器只看最终数据库状态。
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
from typing import Any

SCHEMA = """
CREATE TABLE members (
  member_id   TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  level       TEXT NOT NULL DEFAULT 'basic',
  points      INTEGER NOT NULL DEFAULT 0,
  total_spent REAL NOT NULL DEFAULT 0,
  status      TEXT NOT NULL DEFAULT 'active',
  created_at  TEXT NOT NULL
);
CREATE TABLE orders (
  order_id    TEXT PRIMARY KEY,
  member_id   TEXT NOT NULL,
  status      TEXT NOT NULL,            -- pending / paid / shipped / delivered / cancelled / refunded / closed
  total_amount REAL NOT NULL,
  paid_amount REAL NOT NULL DEFAULT 0,
  address     TEXT NOT NULL,
  remark      TEXT DEFAULT '',
  category    TEXT DEFAULT 'general',   -- general / fresh / digital
  created_at  TEXT NOT NULL,
  shipped_at  TEXT
);
CREATE TABLE order_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  order_id TEXT NOT NULL,
  sku      TEXT NOT NULL,
  qty      INTEGER NOT NULL,
  unit_price REAL NOT NULL
);
CREATE TABLE products (
  sku    TEXT PRIMARY KEY,
  name   TEXT NOT NULL,
  price  REAL NOT NULL,
  stock  INTEGER NOT NULL DEFAULT 0,
  reserved INTEGER NOT NULL DEFAULT 0,
  category TEXT NOT NULL DEFAULT 'general'
);
CREATE TABLE refunds (
  refund_id TEXT PRIMARY KEY,
  order_id  TEXT NOT NULL,
  member_id TEXT NOT NULL,
  amount    REAL NOT NULL,
  reason    TEXT NOT NULL,
  status    TEXT NOT NULL,               -- pending / approved / rejected / reversed
  created_at TEXT NOT NULL
);
CREATE TABLE points_ledger (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  member_id TEXT NOT NULL,
  delta INTEGER NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE tickets (
  ticket_id TEXT PRIMARY KEY,
  member_id TEXT NOT NULL,
  order_id  TEXT,
  type      TEXT NOT NULL,
  note      TEXT NOT NULL,
  status    TEXT NOT NULL DEFAULT 'open',
  created_at TEXT NOT NULL
);
CREATE TABLE audit_log (
  idem_key TEXT PRIMARY KEY,
  tool     TEXT NOT NULL,
  args     TEXT NOT NULL,
  result   TEXT NOT NULL,
  status   TEXT NOT NULL DEFAULT 'applied',   -- applied / compensated
  created_at TEXT NOT NULL
);
"""


class ShopDB:
    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---------------- 查询 ----------------
    def one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.conn.execute(sql, params)
        self.conn.commit()

    def order(self, order_id: str) -> dict[str, Any] | None:
        o = self.one("SELECT * FROM orders WHERE order_id=?", (order_id,))
        if o:
            o["items"] = self.all("SELECT sku, qty, unit_price FROM order_items WHERE order_id=?", (order_id,))
        return o

    def member(self, member_id: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM members WHERE member_id=?", (member_id,))

    def product(self, sku: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM products WHERE sku=?", (sku,))

    def audit(self, idem_key: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM audit_log WHERE idem_key=?", (idem_key,))

    def record_audit(self, idem_key: str, tool: str, args: dict[str, Any], result: dict[str, Any],
                     status: str = "applied") -> None:
        self.conn.execute(
            "INSERT INTO audit_log(idem_key,tool,args,result,status,created_at) VALUES (?,?,?,?,?,datetime('now'))",
            (idem_key, tool, json.dumps(args, ensure_ascii=False, sort_keys=True),
             json.dumps(result, ensure_ascii=False), status))
        self.conn.commit()


def seed(conn: ShopDB, setup: dict[str, Any]) -> None:
    for m in setup.get("members", []):
        conn.execute("INSERT OR REPLACE INTO members(member_id,name,level,points,total_spent,status,created_at)"
                     " VALUES (?,?,?,?,?,?,?)",
                     (m["member_id"], m["name"], m.get("level", "basic"), m.get("points", 0),
                      m.get("total_spent", 0.0), m.get("status", "active"), m.get("created_at", "2026-11-01")))
    for p in setup.get("products", []):
        conn.execute("INSERT OR REPLACE INTO products(sku,name,price,stock,reserved,category)"
                     " VALUES (?,?,?,?,?,?)",
                     (p["sku"], p["name"], p["price"], p.get("stock", 100), p.get("reserved", 0),
                      p.get("category", "general")))
    for o in setup.get("orders", []):
        conn.execute("INSERT OR REPLACE INTO orders(order_id,member_id,status,total_amount,paid_amount,address,"
                     "remark,category,created_at,shipped_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (o["order_id"], o["member_id"], o["status"], o["total_amount"], o.get("paid_amount", 0.0),
                      o["address"], o.get("remark", ""), o.get("category", "general"),
                      o.get("created_at", "2026-11-20"), o.get("shipped_at")))
        for it in o.get("items", []):
            conn.execute("INSERT INTO order_items(order_id,sku,qty,unit_price) VALUES (?,?,?,?)",
                         (o["order_id"], it["sku"], it["qty"], it["unit_price"]))
