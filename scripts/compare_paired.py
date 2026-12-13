"""配对比较两次评测（同一批任务，逐任务成功/失败），输出差值、置信区间与胜负计数。

用途：SFT 前后、提示词/工具改动前后的回归判断。只读取原始逐条结果（jsonl），不重新跑模型。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.eval.stats import paired_bootstrap  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402


def load(path: str | pathlib.Path) -> dict[str, float]:
    by: dict[str, list[bool]] = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by.setdefault(r["task_id"], []).append(bool(r["success"]))
    return {k: statistics.mean(v) for k, v in by.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-log", required=True)
    ap.add_argument("--after-log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="before/after")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()

    before, after = load(a.before_log), load(a.after_log)
    common = sorted(set(before) & set(after))
    if not common:
        raise SystemExit("两次评测没有共同任务")
    b = [before[t] for t in common]
    f = [after[t] for t in common]
    res = paired_bootstrap(f, b, seed=0)
    wins = sum(1 for x, y in zip(f, b) if x > y)
    losses = sum(1 for x, y in zip(f, b) if x < y)
    metrics = {
        "n_tasks": len(common),
        "before_success": statistics.mean(b),
        "after_success": statistics.mean(f),
        "diff": res.diff,
        "ci95": [res.ci_low, res.ci_high],
        "p_value": res.p_value,
        "significant": res.significant,
        "wins": wins, "losses": losses, "ties": len(common) - wins - losses,
    }
    path = write_result(a.out, metrics, {"label": a.label, "before_log": a.before_log,
                                         "after_log": a.after_log},
                        seed=0, allow_dirty=a.allow_dirty)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("结果写入", path)


if __name__ == "__main__":
    main()
