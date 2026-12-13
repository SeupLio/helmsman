"""本地 OpenAI 兼容服务：transformers + 跨请求前缀 KV 缓存（vLLM 不可用时的等价实现）。

为什么自己写：
- 本机没有 docker，vLLM 安装在受限网络下反复中断（见 ADR-003）；
- 我们需要真实的 TTFT、TPOT、前缀缓存命中与 `/metrics`，而不是 mock。
实现要点：
- 同一 token 前缀的 `past_key_values` 会被缓存并 crop 复用，命中长度作为 `cached_tokens` 返回；
- 贪心解码（temperature=0），输出解析 Qwen 的 `<tool_call>{...}</tool_call>` 为 OpenAI tool_calls；
- `/metrics` 暴露 `vllm:num_requests_running/waiting` 兼容名字 + 前缀缓存计数器。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import threading
import time
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class PrefixCache:
    """极简前缀 KV 缓存：LRU + 最长公共前缀复用。"""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max_entries
        self.entries: list[tuple[list[int], Any]] = []
        self.hits = 0
        self.queries = 0
        self.cached_tokens = 0

    def lookup(self, ids: list[int]) -> tuple[int, Any | None]:
        """只接受“缓存序列是新输入的前缀”的命中，避免 crop 改写共享缓存。"""
        self.queries += 1
        best_len, best_cache = 0, None
        for tokens, cache in self.entries:
            n = len(tokens)
            if n < 16 or n > len(ids):
                continue
            if ids[:n] == tokens and n > best_len:
                # 必须留给模型至少 1 个输入 token
                best_len, best_cache = min(n, len(ids) - 1), cache
        if best_cache is not None:
            self.hits += 1
            self.cached_tokens += best_len
        return best_len, best_cache

    def put(self, ids: list[int], cache: Any) -> None:
        self.entries.append((ids, cache))
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)


class Engine:
    def __init__(self, model_path: str, dtype: str = "bfloat16", device: str = "cuda",
                 adapter: str | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=getattr(torch, dtype), trust_remote_code=True)
        self.model.to(device)
        if adapter:
            from peft import PeftModel

            # 合并 LoRA 权重：推理路径与新起一个 base 服务完全相同，避免额外延迟
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        self.cache = PrefixCache()
        self.running = 0
        self.waiting = 0
        self.lock = threading.Lock()
        self.model_name = os.path.basename(model_path.rstrip("/")) + (f"+{os.path.basename(adapter)}" if adapter else "")

    def _prompt(self, body: dict[str, Any]) -> str:
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        try:
            return self.tokenizer.apply_chat_template(messages, tools=tools or None,
                                                      tokenize=False, add_generation_prompt=True)
        except Exception:
            # 模型模板不支持 tools 时退化为纯文本（工具调用仍可被 RE 解析）
            text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)
            if tools:
                text += "\n可用工具：\n" + json.dumps(tools, ensure_ascii=False)
            return text + "\nassistant:"

    @torch.inference_mode()
    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:      # 单卡串行：并发请求排队，避免共享 KV 缓存被并发改写
            self.running += 1
            try:
                return self._generate_locked(body)
            finally:
                self.running -= 1

    def _generate_locked(self, body: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = self._prompt(body)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
        lcp, cached = self.cache.lookup(ids)
        past = cached
        if past is not None:
            # 至少留 1 个 token 作为输入：完全命中的话把 KV 裁到 len-1
            lcp = min(lcp, len(ids) - 1)
            try:
                past = past.crop(lcp)
            except Exception:  # 旧版 cache 不支持 crop 时放弃命中
                past, lcp = None, 0
        feed = ids[lcp:] if past is not None else ids
        input_ids = torch.tensor([feed], dtype=torch.long, device=self.model.device)
        max_new = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") or 0.0)
        top_p = float(body.get("top_p") or 1.0)
        seed = body.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))          # 采样可复现：同一 seed + 同一上下文 → 同一输出
        ttft = None
        out_ids: list[int] = []
        cur_past = past
        for step in range(max_new):
            o = self.model(input_ids=input_ids, past_key_values=cur_past, use_cache=True)
            logits = o.logits[:, -1, :]
            if temperature > 0:
                scaled = logits / max(temperature, 1e-5)
                probs = torch.softmax(scaled, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    sorted_probs[cum - sorted_probs > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
                    probs = probs / probs.sum(dim=-1, keepdim=True)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())
            cur_past = o.past_key_values
            if step == 0:
                # 只缓存“提示词前缀”的 KV：后续请求只要前缀相同就能命中
                cache_obj = cur_past
                if not hasattr(cache_obj, "crop"):     # 旧版 transformers 返回 tuple
                    from transformers.cache_utils import DynamicCache

                    cache_obj = DynamicCache.from_legacy_cache(cache_obj)
                self.cache.put(ids, cache_obj)
            out_ids.append(nxt)
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            if nxt == self.tokenizer.eos_token_id:
                break
            input_ids = torch.tensor([[nxt]], device=self.model.device)
        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        calls = []
        for i, m in enumerate(TOOL_CALL_RE.finditer(text)):
            try:
                d = json.loads(m.group(1))
                args = d.get("arguments") or {}
                if isinstance(args, str):
                    # 模型可能把 arguments 再编码成字符串
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        pass
                calls.append({"id": f"call_{i}", "type": "function",
                              "function": {"name": d.get("name", ""),
                                           "arguments": json.dumps(args, ensure_ascii=False)}})
            except json.JSONDecodeError:
                continue
        content = TOOL_CALL_RE.sub("", text).strip() or None
        latency = (time.perf_counter() - t0) * 1000
        return {"model": body.get("model") or self.model_name,
                "choices": [{"message": {"role": "assistant", "content": content,
                                         "tool_calls": calls or None},
                             "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                          "prompt_tokens_details": {"cached_tokens": lcp}},
                "ttft_ms": ttft, "latency_ms": latency}


def build_app(engine: Engine) -> FastAPI:
    app = FastAPI()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "model": engine.model_name}

    @app.post("/v1/chat/completions")
    async def chat(req: Request) -> JSONResponse:
        body = await req.json()
        result = await asyncio.to_thread(engine.generate, body)
        return JSONResponse(result)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        c = engine.cache
        lines = [
            "# TYPE vllm:num_requests_running gauge", f"vllm:num_requests_running {engine.running}",
            "# TYPE vllm:num_requests_waiting gauge", f"vllm:num_requests_waiting {engine.waiting}",
            "# TYPE helmsman_prefix_cache_queries_total counter",
            f"helmsman_prefix_cache_queries_total {c.queries}",
            "# TYPE helmsman_prefix_cache_hits_total counter", f"helmsman_prefix_cache_hits_total {c.hits}",
            "# TYPE helmsman_prefix_cache_tokens_total counter",
            f"helmsman_prefix_cache_tokens_total {c.cached_tokens}",
        ]
        return "\n".join(lines) + "\n"

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data_disk_2/lipeishuo/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--adapter", default=None, help="LoRA adapter 目录（可选）")
    a = ap.parse_args()
    engine = Engine(a.model, a.dtype, a.device, a.adapter)
    uvicorn.run(build_app(engine), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
