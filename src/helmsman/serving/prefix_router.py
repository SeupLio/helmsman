"""前缀亲和调度：有界负载一致性哈希（Consistent Hashing with Bounded Loads）。

目标：同一会话（相同前缀）尽量落在同一副本，以命中该副本的 prefix cache；
同时任一副本的负载不超过 c × 平均负载，避免热点会话压垮单副本。

对照实验（E5）：轮询 / 最少连接 / 纯一致性哈希 / 本方法；
指标：缓存命中率、p95 TTFT、负载变异系数。
"""
from __future__ import annotations

import asyncio
import bisect
import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..llm.tokenizer import count_tokens


def _h(x: str) -> int:
    return int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "big")


class BoundedLoadRing:
    def __init__(self, replicas: list[str], vnodes: int = 128, c: float = 1.25) -> None:
        if c <= 1.0:
            raise ValueError("c 必须 > 1")
        self.c = c
        self.vnodes = vnodes
        self.replicas = list(replicas)
        self._rebuild()

    def _rebuild(self) -> None:
        self._ring: list[tuple[int, str]] = sorted(
            (_h(f"{r}#{i}"), r) for r in self.replicas for i in range(self.vnodes))
        self._keys = [k for k, _ in self._ring]

    def set_replicas(self, replicas: list[str]) -> None:
        self.replicas = list(replicas)
        self._rebuild()

    # KEY DESIGN: 从哈希环上顺时针找第一个“未超载”的副本；超载上限 = c × 平均负载
    def pick(self, key: str, loads: dict[str, int]) -> str:
        total = sum(loads.get(r, 0) for r in self.replicas) + 1     # +1：把本次请求算进去
        cap = math.ceil(self.c * total / len(self.replicas))
        start = bisect.bisect(self._keys, _h(key)) % len(self._ring)
        seen: set[str] = set()
        for i in range(len(self._ring)):
            r = self._ring[(start + i) % len(self._ring)][1]
            if r in seen:
                continue
            seen.add(r)
            if loads.get(r, 0) < cap:
                return r
            if len(seen) == len(self.replicas):
                break
        return min(self.replicas, key=lambda r: loads.get(r, 0))


def prefix_key(messages: Iterable[dict[str, Any]], prefix_tokens: int = 1024) -> str:
    """取消息序列的前 prefix_tokens 个 token 作为缓存亲和键（按 token 计数，而非字符数）。"""
    parts: list[str] = []
    used = 0
    for m in messages:
        s = str(m.get("content") or "")
        if not s:
            continue
        t = count_tokens(s)
        if used + t <= prefix_tokens:
            parts.append(s)
            used += t
        else:
            remain = max(prefix_tokens - used, 0)
            if remain <= 0:
                break
            ratio = remain / max(t, 1)
            parts.append(s[: max(1, int(len(s) * ratio))])
            break
    return "\n".join(parts)


@dataclass
class ReplicaLoad:
    name: str
    loads: dict[str, int] = field(default_factory=dict)
    inflight: dict[str, int] = field(default_factory=dict)

    def current(self) -> dict[str, int]:
        return {r: max(self.loads.get(r, 0), self.inflight.get(r, 0)) for r in self.loads}


class LoadMonitor:
    """周期性抓取各副本指标里的“运行中 + 排队请求数”。

    指标名随服务端版本变化（vLLM: vllm:num_requests_running/waiting；
    llama.cpp: llamacpp:requests_processing/deferred），因此做成配置项。
    """

    def __init__(self, replicas: list[str],
                 metric_names: tuple[str, ...] = ("vllm:num_requests_running", "vllm:num_requests_waiting",
                                                  "llamacpp:requests_processing", "llamacpp:requests_deferred"),
                 interval_s: float = 0.5) -> None:
        self.replicas = list(replicas)
        self.metric_names = metric_names
        self.interval_s = interval_s
        self.loads: dict[str, int] = {r: 0 for r in self.replicas}
        self.inflight: dict[str, int] = {r: 0 for r in self.replicas}
        self._stop = False

    async def sample_once(self, client: httpx.AsyncClient | None = None) -> dict[str, int]:
        own = client is None
        client = client or httpx.AsyncClient(timeout=2)
        try:
            for r in self.replicas:
                try:
                    resp = await client.get(r.rstrip("/") + "/metrics")
                    total = 0.0
                    for line in resp.text.splitlines():
                        if line.startswith("#") or not line.strip():
                            continue
                        name = line.split("{")[0].split(" ")[0]
                        if name in self.metric_names:
                            total += float(line.rsplit(" ", 1)[1])
                    self.loads[r] = int(total)
                except Exception:
                    pass
        finally:
            if own:
                await client.aclose()
        return self.current()

    async def run(self) -> None:
        async with httpx.AsyncClient(timeout=2) as c:
            while not self._stop:
                await self.sample_once(c)
                await asyncio.sleep(self.interval_s)

    def stop(self) -> None:
        self._stop = True

    def current(self) -> dict[str, int]:
        return {r: max(self.loads[r], self.inflight[r]) for r in self.replicas}


async def proxy_chat(replicas: list[str], ring: BoundedLoadRing, monitor: LoadMonitor,
                     body: dict[str, Any], prefix_tokens: int = 1024) -> tuple[dict[str, Any], str, float]:
    """把一次 chat 请求转发到选中的副本，返回 (响应, 副本, 耗时)。用于离线实验与集成测试。"""
    import time

    key = prefix_key(body.get("messages", []), prefix_tokens)
    target = ring.pick(key, monitor.current())
    monitor.inflight[target] = monitor.inflight.get(target, 0) + 1
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(target.rstrip("/") + "/v1/chat/completions", json=body)
            r.raise_for_status()
            return r.json(), target, (time.perf_counter() - t0) * 1000
    finally:
        monitor.inflight[target] = max(0, monitor.inflight.get(target, 1) - 1)


def parse_metric(text: str, names: tuple[str, ...]) -> float:
    total = 0.0
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = re.split(r"[{ ]", line, maxsplit=1)[0]
        if name in names:
            try:
                total += float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
    return total
