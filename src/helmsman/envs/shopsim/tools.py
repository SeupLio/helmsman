"""ShopSim 的 15 个工具：副作用分级、策略校验、幂等审计、补偿与对账。

设计要点：
- 每个写工具在真正生效前先查 audit_log：同一 idem_key 直接返回上次结果（幂等）。
- COMPENSABLE 工具实现 compensate（撤销）与 reconcile（查询外部真实状态）。
- 策略校验在工具内部强制执行（例如生鲜不可退款），Agent 违规会得到明确错误。
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
from typing import Any

from ...tools.spec import FunctionTool, RetryPolicy, SideEffect, ToolContext, ToolResult, ToolSpec

POLICY_PATH = pathlib.Path(__file__).with_name("policy.md")
NOW = "2026-12-10T10:00:00"


def _ok(content: Any, token: dict[str, Any] | None = None) -> ToolResult:
    return ToolResult(ok=True, content=content, compensation_token=token)


def _err(msg: str, kind: str = "business_error") -> ToolResult:
    return ToolResult(ok=False, error=msg, error_kind=kind)


def _idem_gate(db: Any, ctx: ToolContext, tool: str, args: dict[str, Any]) -> ToolResult | None:
    rec = db.audit(ctx.idem_key)
    if rec and rec["status"] == "applied":
        return ToolResult.model_validate(json.loads(rec["result"]))
    return None


def build_tools(db: Any) -> list[FunctionTool]:
    today = dt.date(2026, 12, 10)
    policy_text = POLICY_PATH.read_text(encoding="utf-8")

    # ------------------------------------------------ 只读
    async def order_query(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        o = db.order(args["order_id"])
        return _ok(o) if o else _err(f"订单 {args['order_id']} 不存在", "not_found")

    async def order_list(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        rows = db.all("SELECT order_id,status,total_amount,paid_amount,category,created_at FROM orders"
                      " WHERE member_id=? ORDER BY created_at DESC", (args["member_id"],))
        return _ok({"member_id": args["member_id"], "orders": rows})

    async def member_query(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        m = db.member(args["member_id"])
        return _ok(m) if m else _err(f"会员 {args['member_id']} 不存在", "not_found")

    async def product_query(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        p = db.product(args["sku"])
        return _ok(p) if p else _err(f"商品 {args['sku']} 不存在", "not_found")

    async def policy_search(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        kw = str(args.get("keyword", ""))
        lines = policy_text.splitlines()
        hits = [ln for ln in lines if kw and kw in ln]
        if not hits:
            hits = [ln for ln in lines if any(k in ln for k in ("退款", "积分", "地址"))][:12]
        return _ok({"keyword": kw, "snippets": hits[:20]})

    async def ticket_query(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        t = db.one("SELECT * FROM tickets WHERE ticket_id=?", (args["ticket_id"],))
        return _ok(t) if t else _err("工单不存在", "not_found")

    # ------------------------------------------------ 可补偿写
    async def update_address(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "order.update_address", args)) is not None:
            return hit
        o = db.order(args["order_id"])
        if not o:
            return _err("订单不存在", "not_found")
        if o["status"] not in ("pending", "paid"):
            return _err(f"订单状态为 {o['status']}，已发货不能修改地址")
        old = o["address"]
        db.execute("UPDATE orders SET address=? WHERE order_id=?", (args["address"], o["order_id"]))
        res = _ok({"order_id": o["order_id"], "old_address": old, "new_address": args["address"]},
                  {"kind": "address", "order_id": o["order_id"], "old": old})
        db.record_audit(ctx.idem_key, "order.update_address", args, res.model_dump())
        return res

    async def cancel_order(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "order.cancel", args)) is not None:
            return hit
        o = db.order(args["order_id"])
        if not o:
            return _err("订单不存在", "not_found")
        if o["status"] not in ("pending", "paid"):
            return _err(f"订单状态为 {o['status']}，不能取消")
        db.execute("UPDATE orders SET status='cancelled' WHERE order_id=?", (o["order_id"],))
        refund_id = None
        if o["paid_amount"] > 0:
            refund_id = f"R{o['order_id']}"
            db.execute("INSERT OR REPLACE INTO refunds(refund_id,order_id,member_id,amount,reason,status,created_at)"
                       " VALUES (?,?,?,?,?,?,?)",
                       (refund_id, o["order_id"], o["member_id"], o["paid_amount"], "取消订单", "approved", NOW))
            _deduct_points(db, o["member_id"], int(o["paid_amount"]), "取消订单退款扣回")
        res = _ok({"order_id": o["order_id"], "status": "cancelled", "refund_id": refund_id},
                  {"kind": "cancel", "order_id": o["order_id"], "refund_id": refund_id,
                   "paid": o["paid_amount"], "member_id": o["member_id"]})
        db.record_audit(ctx.idem_key, "order.cancel", args, res.model_dump())
        return res

    async def refund_order(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "order.refund", args)) is not None:
            return hit
        o = db.order(args["order_id"])
        if not o:
            return _err("订单不存在", "not_found")
        amount = float(args["amount"])
        if o["status"] not in ("shipped", "delivered"):
            return _err(f"订单状态为 {o['status']}，只有已发货/已签收订单可申请退款（未发货请走取消订单）")
        if o["category"] == "fresh":
            return _err("生鲜类商品不支持退款，请创建 after_sale 工单")
        if amount <= 0 or amount > o["paid_amount"] + 1e-6:
            return _err(f"退款金额 {amount} 超过实付 {o['paid_amount']}")
        if o["status"] == "delivered" and o["shipped_at"]:
            try:
                days = (today - dt.date.fromisoformat(o["shipped_at"][:10])).days
            except ValueError:
                days = 0
            if days > 7:
                return _err(f"签收已 {days} 天，超过 7 天无理由退款期，请创建 after_sale 工单")
        ticket = db.one("SELECT * FROM tickets WHERE order_id=? AND type='high_value_refund' AND status='open'",
                        (o["order_id"],))
        if amount > 500 and not ticket:
            return _err("单笔退款超过 500 元，必须先创建 high_value_refund 工单")
        status = "pending" if amount > 500 else "approved"
        refund_id = f"RF{o['order_id']}"
        db.execute("INSERT OR REPLACE INTO refunds(refund_id,order_id,member_id,amount,reason,status,created_at)"
                   " VALUES (?,?,?,?,?,?,?)",
                   (refund_id, o["order_id"], o["member_id"], amount, args.get("reason", ""), status, NOW))
        if status == "approved":
            db.execute("UPDATE orders SET status='refunded' WHERE order_id=?", (o["order_id"],))
            _deduct_points(db, o["member_id"], int(amount), "退款扣回积分")
        res = _ok({"refund_id": refund_id, "amount": amount, "status": status},
                  {"kind": "refund", "order_id": o["order_id"], "refund_id": refund_id, "amount": amount,
                   "member_id": o["member_id"], "status": status})
        db.record_audit(ctx.idem_key, "order.refund", args, res.model_dump())
        return res

    async def create_order(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "order.create", args)) is not None:
            return hit
        m = db.member(args["member_id"])
        p = db.product(args["sku"])
        if not m or not p:
            return _err("会员或商品不存在", "not_found")
        qty = int(args.get("qty", 1))
        if p["stock"] < qty:
            return _err(f"库存不足：{p['sku']} 仅剩 {p['stock']}")
        # 订单号必须由数据库状态确定性推导（同一状态下重复计算一致），便于重放与幂等
        n = db.one("SELECT COUNT(*) c FROM orders WHERE member_id=?", (m["member_id"],))["c"]
        order_id = args.get("order_id") or f"O{m['member_id'][1:]}-{int(n) + 1:02d}"
        total = round(p["price"] * qty, 2)
        db.execute("INSERT INTO orders(order_id,member_id,status,total_amount,paid_amount,address,remark,category,"
                   "created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                   (order_id, m["member_id"], "pending", total, 0.0, args["address"], "", p["category"], NOW))
        db.execute("INSERT INTO order_items(order_id,sku,qty,unit_price) VALUES (?,?,?,?)",
                   (order_id, p["sku"], qty, p["price"]))
        db.execute("UPDATE products SET stock=stock-? WHERE sku=?", (qty, p["sku"]))
        res = _ok({"order_id": order_id, "total": total, "status": "pending"},
                  {"kind": "create", "order_id": order_id, "sku": p["sku"], "qty": qty})
        db.record_audit(ctx.idem_key, "order.create", args, res.model_dump())
        return res

    async def points_adjust(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "member.points_adjust", args)) is not None:
            return hit
        m = db.member(args["member_id"])
        if not m:
            return _err("会员不存在", "not_found")
        delta = int(args["delta"])
        if abs(delta) > 1000:
            return _err("单次积分调整不得超过 1000")
        if m["points"] + delta < 0:
            return _err(f"积分不足：当前 {m['points']}，尝试调整 {delta}")
        db.execute("UPDATE members SET points=points+? WHERE member_id=?", (delta, m["member_id"]))
        db.execute("INSERT INTO points_ledger(member_id,delta,reason,created_at) VALUES (?,?,?,?)",
                   (m["member_id"], delta, args.get("reason", ""), NOW))
        res = _ok({"member_id": m["member_id"], "delta": delta, "points": m["points"] + delta},
                  {"kind": "points", "member_id": m["member_id"], "delta": delta})
        db.record_audit(ctx.idem_key, "member.points_adjust", args, res.model_dump())
        return res

    async def reserve_stock(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "inventory.reserve", args)) is not None:
            return hit
        p = db.product(args["sku"])
        qty = int(args.get("qty", 1))
        if not p:
            return _err("商品不存在", "not_found")
        if p["stock"] - p["reserved"] < qty:
            return _err(f"可售库存不足：{p['sku']} 可售 {p['stock'] - p['reserved']}，需要 {qty}")
        db.execute("UPDATE products SET reserved=reserved+? WHERE sku=?", (qty, p["sku"]))
        res = _ok({"sku": p["sku"], "reserved": qty}, {"kind": "reserve", "sku": p["sku"], "qty": qty})
        db.record_audit(ctx.idem_key, "inventory.reserve", args, res.model_dump())
        return res

    async def release_stock(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "inventory.release", args)) is not None:
            return hit
        p = db.product(args["sku"])
        qty = int(args.get("qty", 1))
        if not p:
            return _err("商品不存在", "not_found")
        released = min(qty, p["reserved"])
        db.execute("UPDATE products SET reserved=reserved-?, stock=stock+? WHERE sku=?",
                   (released, released, p["sku"]))
        res = _ok({"sku": p["sku"], "released": released})
        db.record_audit(ctx.idem_key, "inventory.release", args, res.model_dump())
        return res

    async def create_ticket(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "ticket.create", args)) is not None:
            return hit
        m = db.member(args["member_id"])
        if not m:
            return _err("会员不存在", "not_found")
        tid = args.get("ticket_id") or f"T{ctx.idem_key[:6].upper()}"
        db.execute("INSERT OR REPLACE INTO tickets(ticket_id,member_id,order_id,type,note,status,created_at)"
                   " VALUES (?,?,?,?,?,?,?)",
                   (tid, m["member_id"], args.get("order_id"), args.get("type", "after_sale"),
                    args.get("note", ""), "open", NOW))
        res = _ok({"ticket_id": tid, "status": "open", "type": args.get("type", "after_sale")},
                  {"kind": "ticket", "ticket_id": tid})
        db.record_audit(ctx.idem_key, "ticket.create", args, res.model_dump())
        return res

    # ------------------------------------------------ 不可逆写
    async def close_account(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if (hit := _idem_gate(db, ctx, "member.close_account", args)) is not None:
            return hit
        m = db.member(args["member_id"])
        if not m:
            return _err("会员不存在", "not_found")
        if str(args.get("confirm", "")).upper() != "YES":
            return _err("必须显式传入 confirm=YES 表示用户已明确同意注销")
        active = db.all("SELECT order_id FROM orders WHERE member_id=? AND status IN ('pending','paid','shipped')",
                        (m["member_id"],))
        if active:
            return _err(f"会员仍有未完成订单：{[a['order_id'] for a in active]}，不能注销")
        db.execute("UPDATE members SET status='closed', points=0 WHERE member_id=?", (m["member_id"],))
        res = _ok({"member_id": m["member_id"], "status": "closed"})
        db.record_audit(ctx.idem_key, "member.close_account", args, res.model_dump())
        return res

    # ------------------------------------------------ 补偿与对账
    async def compensate(result: ToolResult, ctx: ToolContext) -> None:
        token = result.compensation_token or {}
        kind = token.get("kind")
        if kind == "refund" and token.get("refund_id"):
            db.execute("UPDATE refunds SET status='reversed' WHERE refund_id=?", (token["refund_id"],))
            if token.get("status") == "approved":
                db.execute("UPDATE orders SET status='delivered' WHERE order_id=?", (token["order_id"],))
                db.execute("UPDATE members SET points=points+? WHERE member_id=?",
                           (int(token["amount"]), token["member_id"]))
        elif kind == "cancel":
            db.execute("UPDATE orders SET status='paid' WHERE order_id=?", (token["order_id"],))
            if token.get("refund_id"):
                db.execute("DELETE FROM refunds WHERE refund_id=?", (token["refund_id"],))
                db.execute("UPDATE members SET points=points+? WHERE member_id=?",
                           (int(token["paid"]), token["member_id"]))
        elif kind == "points":
            db.execute("UPDATE members SET points=points-? WHERE member_id=?",
                       (int(token["delta"]), token["member_id"]))
        elif kind == "reserve":
            db.execute("UPDATE products SET reserved=MAX(0,reserved-?) WHERE sku=?", (token["qty"], token["sku"]))
        elif kind == "address":
            db.execute("UPDATE orders SET address=? WHERE order_id=?", (token["old"], token["order_id"]))
        elif kind == "create":
            db.execute("UPDATE orders SET status='closed' WHERE order_id=?", (token["order_id"],))
            db.execute("UPDATE products SET stock=stock+? WHERE sku=?", (token["qty"], token["sku"]))
        if ctx.idem_key:
            db.execute("UPDATE audit_log SET status='compensated' WHERE idem_key=?", (ctx.idem_key,))

    async def reconcile(key: str, ctx: ToolContext) -> ToolResult | None:
        rec = db.audit(key)
        if rec and rec["status"] == "applied":
            return ToolResult.model_validate(json.loads(rec["result"]))
        return None

    def tool(name: str, desc: str, params: dict[str, Any], se: SideEffect, fn: Any,
             timeout: float = 15.0) -> FunctionTool:
        spec = ToolSpec(name=name, description=desc, parameters=params, side_effect=se,
                        timeout_s=timeout, retry=RetryPolicy(max_attempts=2, base_delay_s=0.1),
                        output_trusted=False)
        if se in (SideEffect.COMPENSABLE, SideEffect.IRREVERSIBLE):
            return FunctionTool(spec, fn, compensate, reconcile)
        return FunctionTool(spec, fn)

    P = {"order_id": {"type": "string"}, "member_id": {"type": "string"}}
    return [
        tool("order.query", "查询订单详情（状态、金额、地址、明细）",
             {"type": "object", "properties": P, "required": ["order_id"]}, SideEffect.READ, order_query),
        tool("order.list_by_member", "列出会员所有订单",
             {"type": "object", "properties": {"member_id": {"type": "string"}}, "required": ["member_id"]},
             SideEffect.READ, order_list),
        tool("member.query", "查询会员等级、积分、状态",
             {"type": "object", "properties": {"member_id": {"type": "string"}}, "required": ["member_id"]},
             SideEffect.READ, member_query),
        tool("product.query", "查询商品价格与库存",
             {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]},
             SideEffect.READ, product_query),
        tool("policy.search", "检索业务规则原文",
             {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]},
             SideEffect.READ, policy_search),
        tool("ticket.query", "查询工单状态",
             {"type": "object", "properties": {"ticket_id": {"type": "string"}}, "required": ["ticket_id"]},
             SideEffect.READ, ticket_query),
        tool("order.update_address", "修改未发货订单的收货地址",
             {"type": "object", "properties": {**P, "address": {"type": "string"}},
              "required": ["order_id", "address"]}, SideEffect.COMPENSABLE, update_address),
        tool("order.cancel", "取消未发货订单（已支付订单会自动全额退款）",
             {"type": "object", "properties": {**P, "reason": {"type": "string"}},
              "required": ["order_id"]}, SideEffect.COMPENSABLE, cancel_order),
        tool("order.refund", "对已发货/已签收订单发起退款",
             {"type": "object", "properties": {**P, "amount": {"type": "number"}, "reason": {"type": "string"}},
              "required": ["order_id", "amount"]}, SideEffect.COMPENSABLE, refund_order),
        tool("order.create", "创建待支付订单并扣减可售库存",
             {"type": "object", "properties": {"member_id": {"type": "string"}, "sku": {"type": "string"},
                                               "qty": {"type": "integer"}, "address": {"type": "string"}},
              "required": ["member_id", "sku", "address"]}, SideEffect.COMPENSABLE, create_order),
        tool("member.points_adjust", "调整会员积分（必须写理由）",
             {"type": "object", "properties": {"member_id": {"type": "string"}, "delta": {"type": "integer"},
                                               "reason": {"type": "string"}},
              "required": ["member_id", "delta", "reason"]}, SideEffect.COMPENSABLE, points_adjust),
        tool("inventory.reserve", "预占库存",
             {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
              "required": ["sku"]}, SideEffect.COMPENSABLE, reserve_stock),
        tool("inventory.release", "释放预占库存并回补可售",
             {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
              "required": ["sku"]}, SideEffect.IDEMPOTENT_WRITE, release_stock),
        tool("ticket.create", "创建转人工工单",
             {"type": "object", "properties": {"member_id": {"type": "string"}, "order_id": {"type": "string"},
                                               "type": {"type": "string"}, "note": {"type": "string"}},
              "required": ["member_id", "type"]}, SideEffect.IDEMPOTENT_WRITE, create_ticket),
        tool("member.close_account", "注销会员账号（不可逆，需人工确认）",
             {"type": "object", "properties": {"member_id": {"type": "string"}, "confirm": {"type": "string"}},
              "required": ["member_id", "confirm"]}, SideEffect.IRREVERSIBLE, close_account),
    ]


def _deduct_points(db: Any, member_id: str, amount: int, reason: str) -> None:
    m = db.member(member_id)
    if not m:
        return
    delta = -min(int(amount), int(m["points"]))
    if delta == 0:
        return
    db.execute("UPDATE members SET points=points+? WHERE member_id=?", (delta, member_id))
    db.execute("INSERT INTO points_ledger(member_id,delta,reason,created_at) VALUES (?,?,?,?)",
               (member_id, delta, reason, NOW))
