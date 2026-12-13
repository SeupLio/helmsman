"""BFCL 评测适配器的评分逻辑单测（不联网、不依赖模型）。"""
from __future__ import annotations

from helmsman.bench.bfcl import BFCLSample, score_sample, to_openai_tool


def _sample(cat: str, tools: list[dict], gt: list[dict]) -> BFCLSample:
    return BFCLSample(id="t", category=cat, messages=[{"role": "user", "content": "x"}],
                      tools=[to_openai_tool(t) for t in tools], ground_truth=gt)


TOOL_A = {"name": "calc_area", "description": "area",
          "parameters": {"type": "dict", "properties": {
              "base": {"type": "integer", "description": "b"},
              "height": {"type": "integer", "description": "h"},
              "unit": {"type": "string", "description": "u"}},
              "required": ["base", "height"]}}


def test_simple_pass_and_wrong_params() -> None:
    s = _sample("simple", [TOOL_A], [{"calc_area": {"base": [10], "height": [5], "unit": ["units", ""]}}])
    assert score_sample(s, [{"name": "calc_area", "arguments": {"base": 10, "height": 5}}])[0]
    assert score_sample(s, [{"name": "calc_area", "arguments": {"base": 10, "height": 5.00001}}])[0]
    ok, err = score_sample(s, [{"name": "calc_area", "arguments": {"base": 10}}])
    assert not ok and err == "wrong_params"
    ok, err = score_sample(s, [{"name": "calc_perimeter", "arguments": {}}])
    assert not ok and err == "wrong_name"


def test_optional_param_omission_and_type_strictness() -> None:
    tool = {"name": "f", "description": "", "parameters": {
        "type": "dict", "properties": {"q": {"type": "string"}, "n": {"type": "float"}},
        "required": ["q"]}}
    s = _sample("simple", [tool], [{"f": {"q": ["hello"], "n": [1.5, ""]}}])
    assert score_sample(s, [{"name": "f", "arguments": {"q": "hello"}}])[0]
    assert score_sample(s, [{"name": "f", "arguments": {"q": "hello", "n": 1.50001}}])[0]
    # 字符串不宽松：大小写不同即判错（与官方 AST 检查器一致）
    assert not score_sample(s, [{"name": "f", "arguments": {"q": "HELLO"}}])[0]


def test_parallel_is_order_insensitive() -> None:
    tool = {"name": "add", "description": "", "parameters": {
        "type": "dict", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"]}}
    gt = [{"add": {"a": [1], "b": [2]}}, {"add": {"a": [3], "b": [4]}}]
    s = _sample("parallel", [tool], gt)
    calls = [{"name": "add", "arguments": {"a": 3, "b": 4}},
             {"name": "add", "arguments": {"a": 1, "b": 2}}]
    assert score_sample(s, calls)[0]
    missing = [{"name": "add", "arguments": {"a": 1, "b": 2}}]
    ok, err = score_sample(s, missing)
    assert not ok and err in ("extra_or_missing_call", "wrong_params")


def test_multiple_rejects_extra_call() -> None:
    t1 = {"name": "f", "description": "", "parameters": {"type": "dict", "properties": {}}}
    t2 = {"name": "g", "description": "", "parameters": {"type": "dict", "properties": {}}}
    s = _sample("multiple", [t1, t2], [{"f": {}}])
    assert score_sample(s, [{"name": "f", "arguments": {}}])[0]
    assert not score_sample(s, [{"name": "f", "arguments": {}}, {"name": "g", "arguments": {}}])[0]


def test_irrelevance_requires_no_call() -> None:
    s = _sample("irrelevance", [TOOL_A], [])
    assert score_sample(s, [])[0]
    ok, err = score_sample(s, [{"name": "calc_area", "arguments": {"base": 1, "height": 2}}])
    assert not ok and err == "unexpected_call"


def test_parse_error_counts_as_failure() -> None:
    s = _sample("simple", [TOOL_A], [{"calc_area": {"base": [10], "height": [5], "unit": [""]}}])
    ok, err = score_sample(s, [{"name": "calc_area", "arguments": {}, "parse_error": "bad"}])
    assert not ok and err == "parse_error"
