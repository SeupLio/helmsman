"""LLM 网关：OpenAI 兼容客户端 + 录制/回放 + 可脚本化假模型。

- 兼容 vLLM / SGLang / llama.cpp / 各家 API 的 /v1/chat/completions。
- usage 解析 cached tokens（OpenAI 风格 prompt_tokens_details.cached_tokens；
  vLLM 亦有该字段；llama.cpp 在 timings.cached_n 中返回，做兼容解析）。
- ReplayClient 按 (run_id, call_index) 返回录制响应，并校验请求哈希；
  不一致时抛 ReplayDivergence —— 回放永不重新生成。
- 流式模式用于测量 TTFT（首 token 时间）。
"""
from __future__ import annotations

import json
import time
from typing import Any, Protocol
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from ..core.events import request_hash


class ToolCallOut(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCallOut] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    model: str = ""
    finish_reason: str | None = None


class LLMRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    params: dict[str, Any] = Field(default_factory=lambda: {"temperature": 0.0})
    call_index: int = 0
    run_id: UUID | None = None

    def hash(self) -> str:
        return request_hash(self.model, self.messages, self.tools, self.params)


class LLMClient(Protocol):
    async def complete(self, req: LLMRequest) -> LLMResponse: ...


class ReplayDivergence(RuntimeError):
    """回放时请求与录制不一致：说明上下文排布/工具集/参数发生了变化。"""


def _parse_tool_calls(raw: list[dict[str, Any]]) -> list[ToolCallOut]:
    out = []
    for c in raw:
        fn = c.get("function", {})
        s = fn.get("arguments") or "{}"
        err: str | None = None
        args: dict[str, Any] = {}
        try:
            parsed = json.loads(s) if isinstance(s, str) else dict(s)
            if isinstance(parsed, str):
                # 有些模型会把 arguments 再编码成字符串（双重 JSON），这里解开
                parsed = json.loads(parsed)
            if not isinstance(parsed, dict):
                raise ValueError("arguments must be an object")
            args = parsed
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        out.append(ToolCallOut(id=c.get("id", ""), name=fn.get("name", ""), arguments=args,
                               raw_arguments=s if err else None, parse_error=err))
    return out


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str = "EMPTY", timeout_s: float = 180.0,
                 max_retries: int = 4, extra_headers: dict[str, str] | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        headers.update(extra_headers or {})
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s)
        self.max_retries = max_retries
        self.network_calls = 0

    async def close(self) -> None:
        await self._http.aclose()

    async def complete(self, req: LLMRequest) -> LLMResponse:
        body: dict[str, Any] = {"model": req.model, "messages": req.messages, **req.params}
        if req.tools:
            body["tools"] = req.tools
            body.setdefault("tool_choice", "auto")
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return await self._once(body, req)
            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError) as e:
                last = e
                status = getattr(getattr(e, "response", None), "status_code", 0)
                if status and status < 500 and status != 429:
                    raise
                import asyncio

                await asyncio.sleep(min(8.0, 0.5 * 2 ** attempt))
        raise RuntimeError(f"LLM call failed after retries: {last!r}")

    async def _once(self, body: dict[str, Any], req: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        self.network_calls += 1
        if body.get("stream"):
            return await self._stream(body, req, t0)
        r = await self._http.post("/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        latency = (time.perf_counter() - t0) * 1000
        return self._to_response(data, req, latency, None)

    async def _stream(self, body: dict[str, Any], req: LLMRequest, t0: float) -> LLMResponse:
        body = dict(body)
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        content_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        ttft: float | None = None
        usage: dict[str, Any] = {}
        finish: str | None = None
        async with self._http.stream("POST", "/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    d = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        content_parts.append(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        i = tc.get("index", 0)
                        slot = calls.setdefault(i, {"id": "", "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        latency = (time.perf_counter() - t0) * 1000
        data = {"choices": [{"message": {"content": "".join(content_parts) or None,
                                         "tool_calls": [calls[k] for k in sorted(calls)] or None},
                             "finish_reason": finish}],
                "usage": usage, "model": req.model}
        return self._to_response(data, req, latency, ttft)

    @staticmethod
    def _to_response(data: dict[str, Any], req: LLMRequest, latency: float,
                     ttft: float | None) -> LLMResponse:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        u = data.get("usage") or {}
        details = u.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or u.get("cached_tokens") or 0
        timings = data.get("timings") or {}
        if not cached and timings.get("cached_n"):
            cached = int(timings["cached_n"])
        return LLMResponse(
            content=msg.get("content"),
            tool_calls=_parse_tool_calls(msg.get("tool_calls") or []),
            usage=Usage(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                        cached_tokens=cached),
            latency_ms=latency, ttft_ms=ttft, model=data.get("model", req.model),
            finish_reason=choice.get("finish_reason"))


class ReplayClient:
    """KEY DESIGN: 回放时绝不重新生成；只返回录制值，并用请求哈希定位第一处分歧。"""

    def __init__(self, recorded: dict[int, tuple[str, LLMResponse]], strict: bool = True) -> None:
        self._rec = recorded
        self._strict = strict
        self.network_calls = 0

    @property
    def expected_calls(self) -> int:
        return len(self._rec)

    async def complete(self, req: LLMRequest) -> LLMResponse:
        if req.call_index not in self._rec:
            raise ReplayDivergence(f"no recording for call_index={req.call_index}")
        h, resp = self._rec[req.call_index]
        if self._strict and h != req.hash():
            raise ReplayDivergence(
                f"request differs at call_index={req.call_index}: recorded={h[:12]} recomputed={req.hash()[:12]}")
        return resp


class ScriptedLLM:
    """按脚本返回固定工具调用的假模型。

    用途：H1a 内核语义测试。脚本是 call_index -> LLMResponse；越界时返回最终答复。
    这是测试替身，不是“mock 被测对象”：被测对象是内核与事件存储，真实存储与真实进程都在。
    """

    def __init__(self, script: list[LLMResponse], final: str = "done") -> None:
        self.script = script
        self.final = final
        self.calls: list[LLMRequest] = []

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls.append(req)
        if req.call_index < len(self.script):
            return self.script[req.call_index]
        return LLMResponse(content=self.final, model=req.model, finish_reason="stop")


def build_recorded_index(events: list[Any]) -> dict[int, tuple[str, LLMResponse]]:
    """从事件流重建回放索引：call_index -> (request_hash, response)。"""
    from ..core.events import EventType

    reqs = {e.payload["call_index"]: e.payload["request_hash"] for e in events
            if e.type == EventType.LLM_REQUESTED}
    out: dict[int, tuple[str, LLMResponse]] = {}
    for e in events:
        if e.type == EventType.LLM_COMPLETED:
            ci = e.payload["call_index"]
            out[ci] = (reqs.get(ci, ""), LLMResponse.model_validate(e.payload["response"]))
    return out
