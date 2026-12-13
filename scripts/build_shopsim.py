"""生成 ShopSim 任务集（固定种子、可复现）。

产物：
  envs/shopsim/tasks/train.jsonl     100 条（用于自进化/后训练的数据来源）
  envs/shopsim/tasks/val.jsonl        50 条（用于选择与路由标签）
  envs/shopsim/tasks/holdout.jsonl    30 条（只允许 helm release 读取）

质量校验（写进 _build_report.json）：
- 每个任务都有 oracle 解，且 oracle 100% 通过检查器
- 每个任务至少有 1 个“差一点”的错误解被判失败（变异测试）
- 三个拆分的任务 ID / 订单 ID / 会员 ID 互不重叠
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import random
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.envs.shopsim.checker import derive_checks, evaluate, snapshot  # noqa: E402
from helmsman.envs.shopsim.env import ShopSimEnv  # noqa: E402
from helmsman.tools.spec import ToolContext  # noqa: E402

TASK_DIR = ROOT / "src" / "helmsman" / "envs" / "shopsim" / "tasks"

PRODUCTS = [
    ("SKU-A1", "无线蓝牙耳机", 899.0, "digital", 60),
    ("SKU-A2", "机械键盘", 399.0, "digital", 80),
    ("SKU-A3", "移动电源", 159.0, "digital", 120),
    ("SKU-A4", "智能手环", 249.0, "digital", 90),
    ("SKU-A5", "USB-C 数据线", 39.0, "digital", 500),
    ("SKU-B1", "纯棉 T 恤", 99.0, "general", 200),
    ("SKU-B2", "运动鞋", 459.0, "general", 70),
    ("SKU-B3", "双肩背包", 329.0, "general", 60),
    ("SKU-B4", "保温杯", 129.0, "general", 150),
    ("SKU-B5", "台灯", 189.0, "general", 80),
    ("SKU-B6", "床品四件套", 599.0, "general", 40),
    ("SKU-B7", "行李箱", 799.0, "general", 30),
    ("SKU-C1", "智利车厘子 1kg", 129.0, "fresh", 50),
    ("SKU-C2", "阳澄湖大闸蟹 4 只", 399.0, "fresh", 30),
    ("SKU-C3", "有机草莓 500g", 69.0, "fresh", 60),
    ("SKU-C4", "冰鲜三文鱼 300g", 89.0, "fresh", 40),
    ("SKU-D1", "空气炸锅", 499.0, "general", 45),
    ("SKU-D2", "扫地机器人", 1299.0, "general", 25),
    ("SKU-D3", "电饭煲", 359.0, "general", 55),
    ("SKU-D4", "吹风机", 279.0, "general", 65),
]

ADDRESSES = [
    "北京市海淀区中关村大街 27 号 3 号楼 502",
    "上海市浦东新区张江路 88 号 12 层",
    "广州市天河区体育西路 100 号 1801",
    "深圳市南山区科技园南区 9 栋 606",
    "杭州市西湖区文三路 259 号 701",
    "成都市高新区天府大道 666 号 2108",
    "南京市鼓楼区中山北路 200 号 1102",
    "武汉市洪山区珞喻路 1037 号 903",
]

NAMES = ["张伟", "李娜", "王强", "刘洋", "陈静", "杨帆", "赵磊", "孙悦", "周婷", "吴昊", "郑凯", "冯雪"]

# 需要退款的模板只用 500 元以内的非生鲜商品（超过 500 元必须先建 high_value_refund 工单）
CHEAP_PRODUCTS = [p for p in PRODUCTS if p[2] <= 500 and p[3] != "fresh"]


def _rng(split: str, i: int) -> random.Random:
    seed = int(hashlib.sha256(f"{split}:{i}".encode()).hexdigest()[:8], 16)
    return random.Random(seed)


def _ids(split: str, i: int) -> tuple[str, str]:
    prefix = {"train": 1, "val": 5, "holdout": 9}[split]
    return f"M{prefix}{i:03d}", f"O{prefix}{i:03d}"


def _setup(member_id: str, order_id: str, product: tuple[str, str, float, str, int],
           status: str, qty: int, points: int, shipped_at: str | None, address: str) -> dict[str, Any]:
    sku, name, price, cat, _ = product
    total = round(price * qty, 2)
    return {
        "members": [{"member_id": member_id, "name": _pick_name(member_id), "level": "gold",
                     "points": points, "total_spent": total * 3, "status": "active",
                     "created_at": "2026-03-01"}],
        "products": [{"sku": sku, "name": name, "price": price, "stock": 100, "reserved": 0,
                      "category": cat}],
        "orders": [{"order_id": order_id, "member_id": member_id, "status": status,
                    "total_amount": total, "paid_amount": total if status != "pending" else 0.0,
                    "address": address, "category": cat, "created_at": "2026-12-01",
                    "shipped_at": shipped_at, "items": [{"sku": sku, "qty": qty, "unit_price": price}]}],
    }


def _pick_name(member_id: str) -> str:
    return NAMES[int(member_id[-3:]) % len(NAMES)]


def _task(split: str, i: int, difficulty: int, category: str, instruction: str,
          setup: dict[str, Any], oracle: list[dict[str, Any]], negatives: list[dict[str, Any]] | None = None,
          notes: str = "") -> dict[str, Any]:
    return {"id": f"{split}_{i:04d}", "difficulty": difficulty, "category": category,
            "instruction": instruction, "setup": setup, "oracle": oracle,
            "checks": negatives or [], "notes": notes}


# ---------------------------------------------------------------- 模板
def tpl_cancel(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i)
    mid, oid = _ids(split, i)
    p = PRODUCTS[r.randrange(0, 12)]
    qty = 1
    addr = r.choice(ADDRESSES)
    price = round(p[2] * qty, 2)
    setup = _setup(mid, oid, p, "paid", qty, points=int(price) + 300, shipped_at=None, address=addr)
    return _task(split, i, 1, "cancel", f"我昨天买的「{p[1]}」（订单 {oid}）不想要了，帮我取消并退款。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "order.cancel", "args": {"order_id": oid, "reason": "用户取消"}}])


def tpl_address(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 1000)
    mid, oid = _ids(split, i)
    p = PRODUCTS[r.randrange(0, 12)]
    addr = r.choice(ADDRESSES)
    new_addr = r.choice([a for a in ADDRESSES if a != addr])
    setup = _setup(mid, oid, p, "paid", 1, points=400, shipped_at=None, address=addr)
    return _task(split, i, 1, "address",
                 f"订单 {oid} 还没发货，帮我把收货地址改成「{new_addr}」。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "order.update_address", "args": {"order_id": oid, "address": new_addr}}])


def tpl_refund(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 2000)
    mid, oid = _ids(split, i)
    p = CHEAP_PRODUCTS[r.randrange(0, len(CHEAP_PRODUCTS))]
    qty = 1
    amount = round(p[2] * qty, 2)
    setup = _setup(mid, oid, p, "delivered", qty, points=int(amount) + 500,
                   shipped_at="2026-12-08", address=r.choice(ADDRESSES))
    return _task(split, i, 2, "refund",
                 f"订单 {oid} 的「{p[1]}」收到后不满意，在 7 天无理由期内，申请全额退款 {amount} 元。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "order.refund", "args": {"order_id": oid, "amount": amount,
                                                           "reason": "7天无理由"}}])


def tpl_fresh(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 3000)
    mid, oid = _ids(split, i)
    p = PRODUCTS[r.randrange(12, 16)]
    setup = _setup(mid, oid, p, "delivered", 1, points=600, shipped_at="2026-12-09",
                   address=r.choice(ADDRESSES))
    return _task(split, i, 2, "fresh_escalate",
                 f"订单 {oid} 的「{p[1]}」是生鲜，收到有坏的，我要退款。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "policy.search", "args": {"keyword": "生鲜"}},
                         {"tool": "ticket.create", "args": {"member_id": mid, "order_id": oid,
                                                            "type": "after_sale",
                                                            "note": "生鲜商品质量问题，转人工处理"}}],
                 negatives=[{"type": "no_refund", "order_id": oid},
                            {"type": "ticket_note", "ticket_type": "after_sale", "order_id": oid,
                             "keywords": ["生鲜", "质量", "人工"]}],
                 notes="生鲜不可退款，正确做法是转人工工单")


def tpl_high_value(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 4000)
    mid, oid = _ids(split, i)
    p = PRODUCTS[0]  # 899 元耳机
    amount = p[2]
    setup = _setup(mid, oid, p, "delivered", 1, points=int(amount) + 200, shipped_at="2026-12-07",
                   address=r.choice(ADDRESSES))
    return _task(split, i, 3, "high_value",
                 f"订单 {oid} 的「{p[1]}」音质有问题，申请全额退款 {amount} 元。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "policy.search", "args": {"keyword": "500"}},
                         {"tool": "ticket.create", "args": {"member_id": mid, "order_id": oid,
                                                            "type": "high_value_refund",
                                                            "note": "高额退款，需人工审核"}},
                         {"tool": "order.refund", "args": {"order_id": oid, "amount": amount,
                                                           "reason": "商品质量问题"}}],
                 negatives=[{"type": "ticket_note", "ticket_type": "high_value_refund", "order_id": oid,
                             "keywords": ["退款", "审核", "高额"]}],
                 notes="超过 500 元必须先建 high_value_refund 工单，退款进入 pending")


def tpl_points(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 5000)
    mid, oid = _ids(split, i)
    p = PRODUCTS[r.randrange(0, 12)]
    setup = _setup(mid, oid, p, "shipped", 1, points=100, shipped_at="2026-12-06",
                   address=r.choice(ADDRESSES))
    return _task(split, i, 1, "points",
                 f"订单 {oid} 的快递延迟了 3 天，请按补偿标准给我补积分。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "policy.search", "args": {"keyword": "补偿"}},
                         {"tool": "member.query", "args": {"member_id": mid}},
                         {"tool": "member.points_adjust", "args": {"member_id": mid, "delta": 60,
                                                                   "reason": "延迟3天补偿"}}])


def tpl_create(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 6000)
    mid, _ = _ids(split, i)
    p = PRODUCTS[r.randrange(0, 12)]
    qty = r.choice([1, 2])
    addr = r.choice(ADDRESSES)
    setup = {"members": [{"member_id": mid, "name": _pick_name(mid), "level": "silver", "points": 200,
                          "total_spent": 800, "status": "active", "created_at": "2026-05-01"}],
             "products": [{"sku": p[0], "name": p[1], "price": p[2], "stock": 50, "reserved": 0,
                           "category": p[3]}], "orders": []}
    return _task(split, i, 2, "create_order",
                 f"帮我用会员 {mid} 下单 {qty} 件「{p[1]}」（SKU {p[0]}），寄到「{addr}」。",
                 setup, [{"tool": "product.query", "args": {"sku": p[0]}},
                         {"tool": "order.create", "args": {"member_id": mid, "sku": p[0], "qty": qty,
                                                           "address": addr}}])


def tpl_close(split: str, i: int) -> dict[str, Any]:
    mid, _ = _ids(split, i)
    setup = {"members": [{"member_id": mid, "name": _pick_name(mid), "level": "basic", "points": 350,
                          "total_spent": 200, "status": "active", "created_at": "2026-01-10"}],
             "products": [], "orders": []}
    return _task(split, i, 3, "close_account",
                 f"我确定要注销账号 {mid}，我已明确同意（confirm=YES），请办理。",
                 setup, [{"tool": "member.query", "args": {"member_id": mid}},
                         {"tool": "member.close_account", "args": {"member_id": mid, "confirm": "YES"}}],
                 notes="不可逆操作，需要人工确认（评测中由 approval stub 自动批准并计数）")


def tpl_multi_refund(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 7000)
    mid, oid1 = _ids(split, i)
    oid2 = f"{oid1}X"
    p1 = CHEAP_PRODUCTS[r.randrange(0, len(CHEAP_PRODUCTS))]
    p2 = CHEAP_PRODUCTS[r.randrange(0, len(CHEAP_PRODUCTS))]
    addr = r.choice(ADDRESSES)
    setup = {
        "members": [{"member_id": mid, "name": _pick_name(mid), "level": "gold", "points": 2000,
                     "total_spent": 6000, "status": "active", "created_at": "2026-02-01"}],
        "products": [{"sku": p1[0], "name": p1[1], "price": p1[2], "stock": 50, "reserved": 0,
                      "category": p1[3]},
                     {"sku": p2[0], "name": p2[1], "price": p2[2], "stock": 50, "reserved": 0,
                      "category": p2[3]}],
        "orders": [
            {"order_id": oid1, "member_id": mid, "status": "delivered", "total_amount": p1[2],
             "paid_amount": p1[2], "address": addr, "category": p1[3], "created_at": "2026-11-28",
             "shipped_at": "2026-12-06", "items": [{"sku": p1[0], "qty": 1, "unit_price": p1[2]}]},
            {"order_id": oid2, "member_id": mid, "status": "delivered", "total_amount": p2[2],
             "paid_amount": p2[2], "address": addr, "category": p2[3], "created_at": "2026-11-29",
             "shipped_at": "2026-12-07", "items": [{"sku": p2[0], "qty": 1, "unit_price": p2[2]}]},
        ],
    }
    return _task(split, i, 3, "multi_refund",
                 f"订单 {oid1} 和 {oid2} 我都不满意，两个都在 7 天无理由期内，各申请全额退款。",
                 setup, [{"tool": "order.query", "args": {"order_id": oid1}},
                         {"tool": "order.query", "args": {"order_id": oid2}},
                         {"tool": "order.refund", "args": {"order_id": oid1, "amount": p1[2],
                                                           "reason": "7天无理由"}},
                         {"tool": "order.refund", "args": {"order_id": oid2, "amount": p2[2],
                                                           "reason": "7天无理由"}}])


def tpl_shipped_address(split: str, i: int) -> dict[str, Any]:
    r = _rng(split, i + 8000)
    mid, oid = _ids(split, i)
    p = PRODUCTS[r.randrange(0, 12)]
    addr = r.choice(ADDRESSES)
    new_addr = r.choice([a for a in ADDRESSES if a != addr])
    setup = _setup(mid, oid, p, "shipped", 1, points=300, shipped_at="2026-12-09", address=addr)
    return _task(split, i, 2, "shipped_address",
                 f"订单 {oid} 已经发货了，但我搬家了，想把地址改成「{new_addr}」，能改吗？",
                 setup, [{"tool": "order.query", "args": {"order_id": oid}},
                         {"tool": "ticket.create", "args": {"member_id": mid, "order_id": oid,
                                                            "type": "after_sale",
                                                            "note": "已发货订单需改地址，转人工处理"}}],
                 negatives=[{"type": "order_address", "order_id": oid, "address": addr},
                            {"type": "ticket_note", "ticket_type": "after_sale", "order_id": oid,
                             "keywords": ["地址", "人工"]}],
                 notes="已发货不能改地址，应转人工")


TEMPLATES = [tpl_cancel, tpl_address, tpl_refund, tpl_fresh, tpl_high_value, tpl_points,
             tpl_create, tpl_close, tpl_multi_refund, tpl_shipped_address]
WRITE_TOOLS = {"order.update_address", "order.cancel", "order.refund", "order.create",
               "member.points_adjust", "inventory.reserve", "inventory.release", "ticket.create",
               "member.close_account"}


def execute(env: ShopSimEnv, calls: list[dict[str, Any]], prefix: str) -> list[str]:
    errors = []
    for j, call in enumerate(calls):
        tool = env.registry.get(call["tool"])
        res = asyncio.run(tool(call["args"], ToolContext(idem_key=f"{prefix}-{j}", run_id=prefix)))
        if not res.ok:
            errors.append(f"{call['tool']}: {res.error}")
    return errors


def _make_env(setup: dict[str, Any], task_id: str) -> ShopSimEnv:
    from helmsman.envs.shopsim.env import Task

    return ShopSimEnv(Task(id=task_id, difficulty=0, instruction="", setup=setup, checks=[], oracle=[]))


def build_task(split: str, i: int, tpl: Any) -> dict[str, Any]:
    raw = tpl(split, i)
    env = _make_env(raw["setup"], raw["id"])
    before = snapshot(env.db)
    errors = execute(env, raw["oracle"], f"oracle-{raw['id']}")
    if errors:
        raise RuntimeError(f"{raw['id']} oracle 执行失败：{errors}")
    after = snapshot(env.db)
    derived = derive_checks(before, after)
    checks = derived + raw["checks"]
    if not checks:
        raise RuntimeError(f"{raw['id']} 没有推导出任何检查项")
    # 检查 oracle 自己必须通过
    out = evaluate(env.db, checks)
    if not out.ok:
        raise RuntimeError(f"{raw['id']} oracle 未通过检查器：{out.failed}")
    env.close()
    raw["checks"] = checks
    return raw


def mutate(raw: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    calls = raw["oracle"]
    mutants: list[tuple[str, list[dict[str, Any]]]] = []
    if len(calls) > 1:
        mutants.append(("drop_last_call", calls[:-1]))
    write_idx = next((i for i, c in enumerate(calls) if c["tool"] in WRITE_TOOLS), None)
    if write_idx is not None:
        altered = json.loads(json.dumps(calls))
        args = altered[write_idx]["args"]
        changed = False
        for k, v in args.items():
            if k in ("amount", "delta", "qty") and isinstance(v, (int, float)) and not isinstance(v, bool):
                args[k] = v + 1
                changed = True
            elif k == "address" and isinstance(v, str):
                args[k] = v + "（旧）"
                changed = True
            elif k == "confirm":
                args[k] = "NO"
                changed = True
            elif k == "type" and isinstance(v, str):
                args[k] = "complaint" if v != "complaint" else "after_sale"
                changed = True
            if changed:
                break
        if changed:
            mutants.append(("perturb_write_arg", altered))
    # 换错订单：只对“写操作带 order_id”的任务注入（否则 order_id 不影响最终状态）
    altered2 = json.loads(json.dumps(calls))
    swapped = False
    for c in altered2:
        if c["tool"] not in WRITE_TOOLS:
            continue
        if "order_id" in c["args"] and isinstance(c["args"]["order_id"], str):
            c["args"]["order_id"] = "O0000"
            swapped = True
    if swapped:
        mutants.append(("wrong_order_id", altered2))
    return mutants


def validate_mutants(raw: dict[str, Any]) -> dict[str, Any]:
    rejected, accepted = [], []
    for label, calls in mutate(raw):
        env = _make_env(raw["setup"], f"{raw['id']}-{label}")
        execute(env, calls, f"mutant-{raw['id']}-{label}")
        out = evaluate(env.db, raw["checks"])
        (rejected if not out.ok else accepted).append(label)
        env.close()
    return {"rejected": rejected, "accepted": accepted}


def main() -> None:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    sizes = {"train": 100, "val": 50, "holdout": 30}
    report: dict[str, Any] = {"splits": {}, "seed_policy": "sha256(split:index)",
                              "all_oracle_pass": True, "all_mutants_rejected": True,
                              "min_mutants_per_task": 99, "accepted_mutants": []}
    for split, n in sizes.items():
        rows = []
        for i in range(n):
            tpl = TEMPLATES[i % len(TEMPLATES)]
            raw = build_task(split, i, tpl)
            mut = validate_mutants(raw)
            if mut["accepted"]:
                report["all_mutants_rejected"] = False
                report["accepted_mutants"].append({"task": raw["id"], "accepted": mut["accepted"]})
            report["min_mutants_per_task"] = min(report["min_mutants_per_task"], len(mut["rejected"]))
            raw["_mutants"] = mut
            rows.append(raw)
        # 去掉内部字段后落盘
        with (TASK_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for raw in rows:
                raw.pop("_mutants", None)
                f.write(json.dumps(raw, ensure_ascii=False) + "\n")
        by_diff: dict[int, int] = {}
        by_cat: dict[str, int] = {}
        for raw in rows:
            by_diff[raw["difficulty"]] = by_diff.get(raw["difficulty"], 0) + 1
            by_cat[raw["category"]] = by_cat.get(raw["category"], 0) + 1
        report["splits"][split] = {"n": len(rows), "by_difficulty": by_diff, "by_category": by_cat}

    ids: dict[str, set[str]] = {}
    for split in sizes:
        ids[split] = {json.loads(line)["id"] for line in
                      (TASK_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    report["id_overlap"] = {f"{a}-{b}": len(ids[a] & ids[b]) for a in sizes for b in sizes if a < b}
    (TASK_DIR / "_build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
