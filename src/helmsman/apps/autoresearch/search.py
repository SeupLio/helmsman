"""AutoResearch 搜索空间与三种方法（Agent / Optuna-TPE / 随机搜索）。

同一个空间、同一份数据、同一个 GPU 预算，保证对照公平。
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Any

SPACE: dict[str, Any] = {
    "model_type": ["din", "dcnv2"],
    "emb_dim": [8, 16, 32],
    "hidden0": [64, 128, 256],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "lr": [3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
    "cross_layers": [1, 2, 3],
    "batch_size": [512, 1024, 2048],
    "epochs": [1, 2],
}


def sample_random(rng: random.Random) -> dict[str, Any]:
    return {k: rng.choice(v) for k, v in SPACE.items()}


def validate(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, choices in SPACE.items():
        v = params.get(k, choices[0])
        if isinstance(choices[0], str):
            out[k] = v if v in choices else choices[0]
        else:
            if v not in choices:
                # 允许接近值：取最近档位
                out[k] = min(choices, key=lambda c: abs(float(c) - float(v)))
            else:
                out[k] = v
    return out


def to_yaml(params: dict[str, Any]) -> str:
    hidden1 = max(32, int(params["hidden0"] // 2))
    return f"""model:
  model_type: {params['model_type']}
  emb_dim: {params['emb_dim']}
  hidden: [{params['hidden0']}, {hidden1}]
  seq_len: 20
  dropout: {params['dropout']}
  cross_layers: {params['cross_layers']}
  weight_decay: {params['weight_decay']}
  lr: {params['lr']}
  batch_size: {params['batch_size']}
  epochs: {params['epochs']}
  num_workers: 8
features:
  use_sequence: true
  use_context: true
  use_cross_features: true
  seq_len: 20
  play_time_buckets: true
  duration_buckets: true
  tab_feature: true
"""


AGENT_PROMPT = """你是推荐算法研究员。目标：在固定 GPU 预算内最大化验证集 GAUC。

可选空间（只能在这些档位里选）：
{space}

历史实验（按时间顺序，val_gauc 越高越好）：
{history}

参考方法卡片（只读摘要）：
{cards}

请输出严格 JSON：{{"reasoning": "...", "params": {{"model_type": "...", "emb_dim": 16, "hidden0": 128,
"dropout": 0.1, "lr": 0.001, "weight_decay": 0.00001, "cross_layers": 2, "batch_size": 1024, "epochs": 1}}}}

要求：
1. 每次只做一个明确假设（例如“MLP 更宽能提升容量”“DIN 的注意力在序列上更有效”）；
2. 不要重复历史里已经试过的完全相同的参数；
3. 结合历史结果做局部搜索，而不是随机乱跳。
只输出 JSON。"""


def build_agent_prompt(history: list[dict[str, Any]], cards: list[str]) -> str:
    space = json.dumps(SPACE, ensure_ascii=False)
    hist = "\n".join(f"- {h['params']} -> val_gauc={h.get('val_gauc')}" for h in history[-12:]) or "（无）"
    card_text = "\n".join(cards[:10])
    return AGENT_PROMPT.format(space=space, history=hist, cards=card_text)


def parse_agent_output(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.lstrip("json").strip()
    try:
        data = json.loads(text)
        params = data.get("params") or data
        return validate(params)
    except Exception:  # noqa: BLE001
        return None


def optuna_tpe(trial_params: dict[str, Any]) -> dict[str, Any]:
    return validate(trial_params)


def best_so_far(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok = [r for r in records if r.get("val_gauc") is not None]
    return max(ok, key=lambda r: r["val_gauc"]) if ok else None
