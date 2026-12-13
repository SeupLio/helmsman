"""BFCL（Berkeley Function Calling Leaderboard）v3 评测适配器。

数据来源：HF 数据集 `gorilla-llm/Berkeley-Function-Calling-Leaderboard`（Apache-2.0），
本模块只复用它的**任务与标准答案**，用我们运行时的 OpenAI 兼容工具调用协议请求模型。

覆盖范围（base 五类，均为官方任务）：
- `simple` / `multiple` / `parallel` / `parallel_multiple`：AST 级别匹配，答案来自官方
  `possible_answer/`；
- `irrelevance`：官方要求“不该调用工具”，我们检查模型是否产生了任何 tool_call。

评分实现说明（与官方 checkers 的关系）：
- 这是对官方 AST checker 的**重实现子集**，不是官方代码；字符串严格相等（去首尾空白）、
  数值容差 1e-4、列表按多重集匹配、字典递归匹配且允许额外键、`""` 表示该参数可省略；
- 官方 BFCL 使用自己的 prompt 模板与执行式评测，本适配器使用模型 chat template 的 tool 注入，
  因此本模块产出的分数**不能**与官方榜单直接对齐，只能用于同环境下的横向对比与回归。
"""
from __future__ import annotations

import asyncio
import json
import math
import pathlib
import statistics
from dataclasses import dataclass, field
from typing import Any

from ..llm.gateway import LLMRequest, LLMResponse, OpenAICompatClient

CATEGORY_FILES = {
    "simple": ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    "multiple": ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
    "parallel": ("BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
    "parallel_multiple": ("BFCL_v3_parallel_multiple.json",
                          "possible_answer/BFCL_v3_parallel_multiple.json"),
    "irrelevance": ("BFCL_v3_irrelevance.json", None),
}

_TYPE_MAP = {
    "dict": "object", "object": "object",
    "float": "number", "number": "number", "integer": "integer", "int": "integer",
    "string": "string", "boolean": "boolean", "bool": "boolean",
    "list": "array", "array": "array", "tuple": "array",
    "any": None,
}


@dataclass
class BFCLSample:
    id: str
    category: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]] = field(default_factory=list)


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _convert_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """BFCL 的 Python 风格类型名 → JSON Schema。"""
    out: dict[str, Any] = {}
    t = schema.get("type")
    jt = _TYPE_MAP.get(t, t) if isinstance(t, str) else None
    if jt:
        out["type"] = jt
    if schema.get("description"):
        out["description"] = schema["description"]
    if "properties" in schema:
        out["properties"] = {k: _convert_schema(v) for k, v in schema["properties"].items()}
    if "items" in schema:
        out["items"] = _convert_schema(schema["items"])
    if schema.get("required"):
        out["required"] = list(schema["required"])
    if "enum" in schema:
        out["enum"] = list(schema["enum"])
    return out


def to_openai_tool(fn: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function",
            "function": {"name": fn["name"],
                         "description": fn.get("description", ""),
                         "parameters": _convert_schema(fn.get("parameters") or {})}}


def load_samples(data_dir: str | pathlib.Path, categories: list[str],
                 limit_per_category: int | None = None) -> list[BFCLSample]:
    root = pathlib.Path(data_dir)
    samples: list[BFCLSample] = []
    for cat in categories:
        qfile, afile = CATEGORY_FILES[cat]
        questions = _read_jsonl(root / qfile)
        answers: dict[str, list[dict[str, Any]]] = {}
        if afile:
            answers = {a["id"]: a["ground_truth"] for a in _read_jsonl(root / afile)}
        if limit_per_category:
            questions = questions[:limit_per_category]
        for q in questions:
            messages = [{"role": m["role"], "content": m["content"]}
                        for turn in q["question"] for m in turn]
            samples.append(BFCLSample(id=q["id"], category=cat, messages=messages,
                                      tools=[to_openai_tool(f) for f in q["function"]],
                                      ground_truth=answers.get(q["id"], [])))
    return samples


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _values_match(expected: Any, actual: Any) -> bool:
    """单个标准答案与模型取值的比较（数值容差 1e-4，字符串严格相等）。"""
    if expected is None or expected == "":
        return actual in (None, "")
    if isinstance(expected, bool):
        return isinstance(actual, bool) and expected == actual
    if _is_number(expected):
        return _is_number(actual) and math.isclose(float(actual), float(expected),
                                                   rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip() == expected.strip()
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        if all(_values_match(e, a) for e, a in zip(expected, actual)):
            return True
        # 多重集回退：元素的语义顺序通常无关（官方对并行调用的参数列表也不区分顺序）
        used = [False] * len(actual)
        for e in expected:
            for i, a in enumerate(actual):
                if not used[i] and _values_match(e, a):
                    used[i] = True
                    break
            else:
                return False
        return True
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _values_match(v, actual[k]) for k, v in expected.items())
    return expected == actual


def _param_ok(name: str, gt_values: list[Any], spec: dict[str, Any],
              actual: dict[str, Any]) -> bool:
    optional = "" in gt_values          # 官方约定：空字符串表示“可省略”
    if name not in actual:
        return optional or name not in spec.get("required", [])
    return any(_values_match(v, actual[name]) for v in gt_values)


def _call_matches(call: dict[str, Any], gt: dict[str, Any],
                  params_by_fn: dict[str, dict[str, Any]]) -> bool:
    if call.get("parse_error"):
        return False
    for fname, params in gt.items():
        if call.get("name") != fname:
            continue
        spec = params_by_fn.get(fname, {"required": [], "properties": {}})
        actual = call.get("arguments") or {}
        if not isinstance(actual, dict):
            return False
        return all(_param_ok(p, vals, spec, actual) for p, vals in params.items())
    return False


def _find_matching(calls: list[dict[str, Any]], gts: list[dict[str, Any]],
                   params_by_fn: dict[str, dict[str, Any]]) -> bool:
    """调用与标准答案之间的完美匹配（回溯；两侧规模都很小）。"""
    if len(calls) != len(gts):
        return False
    unused = list(range(len(calls)))

    def backtrack(i: int) -> bool:
        if i == len(gts):
            return True
        for j in list(unused):
            if _call_matches(calls[j], gts[i], params_by_fn):
                unused.remove(j)
                if backtrack(i + 1):
                    return True
                unused.append(j)
        return False

    return backtrack(0)


def score_sample(sample: BFCLSample, calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """返回 (是否通过, 错误类型)。错误类型用于报告拆解，通过时为 "ok"。"""
    if sample.category == "irrelevance":
        if not calls:
            return True, "ok"
        return False, "unexpected_call"
    if not calls:
        return False, "no_call"
    if any(c.get("parse_error") for c in calls):
        return False, "parse_error"
    params_by_fn: dict[str, dict[str, Any]] = {}
    for tool in sample.tools:
        fn = tool["function"]
        params_by_fn[fn["name"]] = {
            "required": (fn.get("parameters") or {}).get("required") or [],
            "properties": (fn.get("parameters") or {}).get("properties") or {},
        }
    gt_names = {n for gt in sample.ground_truth for n in gt}
    got_names = {c.get("name") for c in calls}
    if not (gt_names & got_names):
        return False, "wrong_name"
    if _find_matching(calls, sample.ground_truth, params_by_fn):
        return True, "ok"
    if got_names != gt_names or len(calls) != len(sample.ground_truth):
        return False, "extra_or_missing_call"
    return False, "wrong_params"


async def run_sample(sample: BFCLSample, client: OpenAICompatClient, model: str,
                     sem: asyncio.Semaphore, max_tokens: int = 512) -> dict[str, Any]:
    async with sem:
        req = LLMRequest(model=model, messages=sample.messages, tools=sample.tools,
                         params={"temperature": 0.0, "max_tokens": max_tokens})
        resp: LLMResponse = await client.complete(req)
        calls = [{"name": c.name, "arguments": c.arguments, "parse_error": c.parse_error}
                 for c in resp.tool_calls]
        ok, err = score_sample(sample, calls)
        return {"id": sample.id, "category": sample.category, "success": ok, "error": err,
                "n_calls": len(calls), "tool_names": [c["name"] for c in calls],
                "arguments": [c["arguments"] for c in calls],
                "content": (resp.content or "")[:200],
                "prompt_tokens": resp.usage.input_tokens,
                "cached_tokens": resp.usage.cached_tokens,
                "completion_tokens": resp.usage.output_tokens,
                "latency_ms": round(resp.latency_ms, 1)}


async def run_bfcl(samples: list[BFCLSample], client: OpenAICompatClient, model: str,
                   concurrency: int = 4, max_tokens: int = 512) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    return await asyncio.gather(*[run_sample(s, client, model, sem, max_tokens) for s in samples])


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in records}):
        sub = [r for r in records if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "accuracy": sum(r["success"] for r in sub) / len(sub),
            "errors": {e: sum(1 for r in sub if r["error"] == e)
                       for e in sorted({r["error"] for r in sub})},
        }
    n = len(records)
    succ = sum(r["success"] for r in records)
    return {
        "n": n,
        "accuracy": succ / n if n else 0.0,
        "macro_accuracy": statistics.mean(v["accuracy"] for v in by_cat.values()) if by_cat else 0.0,
        "by_category": by_cat,
        "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in records) if records else 0,
        "avg_cached_tokens": statistics.mean(r["cached_tokens"] for r in records) if records else 0,
        "avg_latency_ms": statistics.mean(r["latency_ms"] for r in records) if records else 0,
        "p95_latency_ms": sorted(r["latency_ms"] for r in records)[int(0.95 * (n - 1))] if n else 0,
    }
