"""LLM 冒烟：验证 OpenAI 兼容协议 + 工具调用解析（不依赖外部 API）。

两种模式：
1. 设置 HELM_SMOKE_URL（如 http://127.0.0.1:8000/v1）→ 对真实端点做一次带工具的请求；
2. 未设置 → 启动一个进程内假端点，验证我们自己的客户端/解析/计费链路。
输出明确标注使用了哪种模式，避免把“协议冒烟”误当成“真实模型冒烟”。
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from helmsman.llm.gateway import LLMRequest, OpenAICompatClient  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "order.query", "description": "查询订单",
                                           "parameters": {"type": "object",
                                                          "properties": {"order_id": {"type": "string"}},
                                                          "required": ["order_id"]}}}]


class Fake(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if "tools" not in body:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":"tools missing"}')
            return
        resp = {"model": body.get("model", "fake"), "choices": [{"message": {
            "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "order.query", "arguments": "{\"order_id\": \"O1001\"}"}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 18,
                      "prompt_tokens_details": {"cached_tokens": 64}}}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


async def run(url: str, mode: str) -> int:
    client = OpenAICompatClient(url, "EMPTY")
    req = LLMRequest(model="smoke-model", messages=[{"role": "user", "content": "查一下订单 O1001"}],
                     tools=TOOLS, params={"temperature": 0.0})
    resp = await client.complete(req)
    await client.close()
    assert resp.tool_calls, "没有解析出工具调用"
    tc = resp.tool_calls[0]
    assert tc.name == "order.query" and tc.arguments.get("order_id") == "O1001"
    assert resp.usage.cached_tokens == 64, f"cached tokens 解析失败：{resp.usage}"
    print(f"SMOKE PASS [{mode}] tool={tc.name} args={tc.arguments} usage={resp.usage.model_dump()} "
          f"latency={resp.latency_ms:.1f}ms")
    return 0


def main() -> None:
    real = os.environ.get("HELM_SMOKE_URL")
    if real:
        sys.exit(asyncio.run(run(real, "real-endpoint")))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sys.exit(asyncio.run(run(f"http://127.0.0.1:{port}", "in-process-fake")))
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
