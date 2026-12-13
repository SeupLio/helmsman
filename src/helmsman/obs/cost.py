"""成本记账：按模型价目表 + cached token 折扣计算每步成本，并与网关日志对账。"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

from ..core.events import Event, EventType
from ..llm.pricing import PRICE_TABLE_VERSION, Price, cost_of, price_for


@dataclass
class CostBucket:
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, inp: int, out: int, cached: int, cost: float) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cached_tokens += cached
        self.cost_usd += cost


@dataclass
class CostLedger:
    buckets: dict[str, CostBucket] = field(default_factory=dict)
    price_version: str = PRICE_TABLE_VERSION

    def add(self, model: str, inp: int, out: int, cached: int, cost: float | None = None) -> None:
        b = self.buckets.setdefault(model, CostBucket(model=model))
        b.add(inp, out, cached, cost if cost is not None else cost_of(model, inp, out, cached))

    @property
    def total(self) -> float:
        return sum(b.cost_usd for b in self.buckets.values())

    def to_dict(self) -> dict[str, Any]:
        return {"total_usd": round(self.total, 6), "price_version": self.price_version,
                "by_model": {m: {"calls": b.calls, "input": b.input_tokens, "output": b.output_tokens,
                                 "cached": b.cached_tokens, "cost_usd": round(b.cost_usd, 6)}
                             for m, b in self.buckets.items()}}


def ledger_from_events(events: list[Event], table: dict[str, Price] | None = None) -> CostLedger:
    ledger = CostLedger()
    for e in events:
        if e.type == EventType.LLM_COMPLETED:
            u = e.payload.get("usage") or {}
            model = e.payload.get("model") or (e.payload.get("response") or {}).get("model", "unknown")
            ledger.add(model, u.get("input_tokens", 0), u.get("output_tokens", 0), u.get("cached_tokens", 0),
                       cost_of(model, u.get("input_tokens", 0), u.get("output_tokens", 0),
                               u.get("cached_tokens", 0), table))
    return ledger


def reconcile_with_gateway(ledger: CostLedger, gateway_log: str | pathlib.Path,
                           key_id: str | None = None) -> dict[str, Any]:
    """把本地记账与网关日志对账：返回差异比例（误差目标 < 2%）。"""
    path = pathlib.Path(gateway_log)
    total_gw = 0.0
    n = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if key_id and rec.get("key_id") != key_id:
                continue
            total_gw += float(rec.get("cost_usd") or 0.0)
            n += 1
    local = ledger.total
    rel = abs(local - total_gw) / max(total_gw, 1e-9) if total_gw else (0.0 if local == 0 else 1.0)
    return {"local_cost": round(local, 6), "gateway_cost": round(total_gw, 6),
            "rel_error": round(rel, 6), "n_requests": n, "within_2pct": rel <= 0.02}


def price_snapshot() -> dict[str, Any]:
    from ..llm.pricing import DEFAULT_PRICES

    return {m: {"input": p.input_per_m, "output": p.output_per_m, "cached_input": p.cached_input_per_m}
            for m, p in DEFAULT_PRICES.items()} | {"version": PRICE_TABLE_VERSION}


def unit_price(model: str) -> Price:
    return price_for(model)
