"""OpenAI 兼容响应的 tool_calls 解析（含双重 JSON 编码这类真实模型输出）。"""
from __future__ import annotations

from helmsman.llm.gateway import _parse_tool_calls


def _raw(args: object) -> list[dict]:
    return [{"id": "c0", "type": "function", "function": {"name": "order.query", "arguments": args}}]


def test_arguments_json_string_is_parsed() -> None:
    out = _parse_tool_calls(_raw('{"order_id": "O1"}'))
    assert out[0].arguments == {"order_id": "O1"}
    assert out[0].parse_error is None


def test_double_encoded_arguments_are_decoded() -> None:
    out = _parse_tool_calls(_raw('"{\\"order_id\\": \\"O1\\"}"'))
    assert out[0].arguments == {"order_id": "O1"}
    assert out[0].parse_error is None


def test_invalid_arguments_keep_empty_dict_and_error() -> None:
    out = _parse_tool_calls(_raw("{不是 JSON"))
    assert out[0].arguments == {}
    assert out[0].parse_error
    assert out[0].raw_arguments == "{不是 JSON"


def test_dict_arguments_pass_through() -> None:
    out = _parse_tool_calls(_raw({"order_id": "O1"}))
    assert out[0].arguments == {"order_id": "O1"}
