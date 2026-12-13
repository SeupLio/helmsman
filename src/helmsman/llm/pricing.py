"""价目表与成本记账（USD / 1M tokens）。

说明：本项目运行环境没有外部付费 API，成本按“公开价目表 + 本地模型影子价格”计算，
用于路由/缓存的成本对比实验；provenance 中记录价目表版本，避免把估算当账单。
"""
from __future__ import annotations

from dataclasses import dataclass

PRICE_TABLE_VERSION = "2026-12-01"


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None = None


DEFAULT_PRICES: dict[str, Price] = {
    # 本地档：折算自单卡 A100 每小时成本，按吞吐摊到 token（影子价格）
    "local-7b": Price(input_per_m=0.06, output_per_m=0.12, cached_input_per_m=0.012),
    "local-3b": Price(input_per_m=0.03, output_per_m=0.06, cached_input_per_m=0.006),
    "local-1.5b": Price(input_per_m=0.015, output_per_m=0.03, cached_input_per_m=0.003),
    # 中档：主流中杯 API 公开价
    "mid-api": Price(input_per_m=0.50, output_per_m=1.50, cached_input_per_m=0.125),
    # 旗舰档：主流旗舰 API 公开价
    "frontier-api": Price(input_per_m=3.00, output_per_m=15.00, cached_input_per_m=0.30),
}


def price_for(model: str, table: dict[str, Price] | None = None) -> Price:
    t = table or DEFAULT_PRICES
    if model in t:
        return t[model]
    # 前缀匹配：如 "Qwen/Qwen2.5-7B-Instruct" -> local-7b
    for k, v in t.items():
        if model.startswith(k):
            return v
    return Price(0.0, 0.0, 0.0)


def cost_of(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0,
            table: dict[str, Price] | None = None) -> float:
    p = price_for(model, table)
    cached = min(cached_tokens, input_tokens)
    uncached = max(0, input_tokens - cached)
    cached_price = p.cached_input_per_m if p.cached_input_per_m is not None else p.input_per_m
    return (uncached * p.input_per_m + cached * cached_price + output_tokens * p.output_per_m) / 1_000_000
