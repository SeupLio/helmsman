"""E7：双档（1.5B / 7B）真实路由帕累托。

和单测里的合成实验不同，这里每个点都是**真实跑出来的**：
- 小档/大档在每个验证任务上的 success 与 cost 来自 `experiments/shopsim/val_*.jsonl`；
- 路由器的训练标签来自训练集上小档的真实成败（时间/任务无重叠）；
- 阈值扫描时，质量 = 被路由到的那一档在该任务上的真实成功率，成本 = 该档的真实平均成本。

口径：
- 任务成功率对重复次数取平均；成本同样取平均（影子价格，见 llm/pricing.py）；
- `oracle` 是逐任务选择“最便宜且成功”的档位，作为上界参考，不是可部署策略；
- 工作点选择：相对“全走大档”的质量下降 ≤ 2pp 时，成本最低的阈值。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.envs.shopsim.tasks import load_tasks  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402
from helmsman.routing.difficulty import (  # noqa: E402
    TaskFeatures,
    build_features,
    train_router,
)

N_TOOLS = 15


def load_log(path: str | pathlib.Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = by.setdefault(r["task_id"], {"success": [], "cost": [], "tokens": [], "cached": []})
        d["success"].append(bool(r["success"]))
        d["cost"].append(float(r["cost_usd"]))
        d["tokens"].append(float(r["tokens"]))
        d["cached"].append(float(r.get("cached_tokens") or 0))
    return {t: {"success": float(np.mean(v["success"])), "cost": float(np.mean(v["cost"])),
                "tokens": float(np.mean(v["tokens"])), "n": len(v["success"])}
            for t, v in by.items()}


def features_for(task_ids: list[str], split: str, history: list[tuple[list[float], bool]]) -> dict[str, TaskFeatures]:
    tasks = {t.id: t for t in load_tasks(split)}
    out = {}
    for tid in task_ids:
        task = tasks[tid]
        out[tid] = build_features(tid, task.instruction, N_TOOLS, history,
                                  difficulty_hint=task.difficulty)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-log", default="experiments/shopsim/val_1p5b.jsonl")
    ap.add_argument("--large-log", default="experiments/shopsim/val_7b.jsonl")
    ap.add_argument("--train-log", default="experiments/shopsim/train_1p5b.jsonl")
    ap.add_argument("--out", default="experiments/E7/pareto.json")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()

    small = load_log(a.small_log)
    large = load_log(a.large_log)
    train = load_log(a.train_log)
    common = sorted(set(small) & set(large))
    if not common:
        raise SystemExit("两个档位的验证日志没有共同任务：先跑 7B 的 val 评测")

    history = []
    train_feats = features_for(sorted(train), "train", history)
    for tid, f in train_feats.items():
        history.append((f.embedding, train[tid]["success"] >= 0.5))
    router = train_router([(f, train[tid]["success"] >= 0.5) for tid, f in train_feats.items()],
                          tiers=("small", "large"))

    feats = features_for(common, "val", history)
    X = np.vstack([feats[t].vector() for t in common])
    p = router.p_success(X)

    def routed(threshold: float) -> dict[str, float]:
        use_small = p >= threshold
        q = float(np.mean([small[t]["success"] if s else large[t]["success"] for t, s in zip(common, use_small)]))
        c = float(np.mean([small[t]["cost"] if s else large[t]["cost"] for t, s in zip(common, use_small)]))
        return {"threshold": threshold, "quality": q, "cost": c,
                "small_ratio": float(np.mean(use_small))}

    points = [routed(t) for t in [i / 20 for i in range(1, 20)]]
    always_small = {"quality": float(np.mean([small[t]["success"] for t in common])),
                    "cost": float(np.mean([small[t]["cost"] for t in common])), "small_ratio": 1.0}
    always_large = {"quality": float(np.mean([large[t]["success"] for t in common])),
                    "cost": float(np.mean([large[t]["cost"] for t in common])), "small_ratio": 0.0}
    oracle = {"quality": float(np.mean([max(small[t]["success"], large[t]["success"]) for t in common])),
              "cost": float(np.mean([
                  (small[t]["cost"] if small[t]["success"] >= large[t]["success"] else large[t]["cost"])
                  for t in common]))}
    feasible = [q for q in points if q["quality"] >= always_large["quality"] - 0.02]
    best = min(feasible, key=lambda x: x["cost"]) if feasible else min(points, key=lambda x: x["cost"])

    metrics = {
        "n_val_tasks": len(common),
        "n_train_tasks": len(train),
        "repeats_per_task": int(np.mean([small[t]["n"] for t in common])),
        "small": always_small, "large": always_large,
        "router_best": best, "oracle": oracle,
        "points": points,
        "quality_drop_vs_large": always_large["quality"] - best["quality"],
        "cost_saving_vs_large": 1.0 - best["cost"] / max(always_large["cost"], 1e-12),
    }
    config = {"small_log": a.small_log, "large_log": a.large_log, "train_log": a.train_log,
              "router": "logistic+sigmoid(kNN history)", "n_tools": N_TOOLS,
              "selection": "min cost s.t. quality >= always_large - 2pp"}
    path = write_result(a.out, metrics, config, seed=0, allow_dirty=a.allow_dirty)
    print(json.dumps({k: v for k, v in metrics.items() if k != "points"}, ensure_ascii=False, indent=2))
    print("结果写入", path)


if __name__ == "__main__":
    main()
