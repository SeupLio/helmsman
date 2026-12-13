"""Token 计数：优先用真实 tokenizer（HELM_TOKENIZER 指定的 HF 模型目录），
否则回退到确定性启发式（中文 ~1.5 字/token，英文 ~4 字符/token）。"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _tokenizer() -> Any | None:
    path = os.environ.get("HELM_TOKENIZER")
    if not path:
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:  # noqa: BLE001
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    tok = _tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk / 1.5 + other / 4) + 4)


def count_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        total += 4 + count_tokens(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            total += count_tokens(json.dumps(tc, ensure_ascii=False, sort_keys=True))
    return total


def count_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    if not tools:
        return 0
    return count_tokens(json.dumps(tools, ensure_ascii=False, sort_keys=True))
