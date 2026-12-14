"""ShopSim 评测：真实模型 × 任务集 × 重复次数，产出 pass^1 / pass^k / 成本 / 延迟。

要点：
- 每条任务使用独立 SQLite 与独立 run（事件全量落盘，可 helm replay）
- 不可逆工具用 approval stub 自动批准并计数（模拟人工在环，统计时单独报告）
- 并发执行（默认 8），但每条任务内部严格串行，保证因果顺序
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import statistics
import sys
import time
import uuid
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.context.assembler import ContextAssembler  # noqa: E402
from helmsman.core.kernel import Kernel, KernelConfig  # noqa: E402
from helmsman.core.state import fold  # noqa: E402
from helmsman.core.store import SQLiteEventStore  # noqa: E402
from helmsman.envs.shopsim.env import ShopSimEnv, Task  # noqa: E402
from helmsman.envs.shopsim.tasks import load_tasks  # noqa: E402
from helmsman.eval.stats import pass_at_k, pass_power_k, rate_ci  # noqa: E402
from helmsman.llm.gateway import OpenAICompatClient  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402


async def run_one(task: Task, client: OpenAICompatClient, model: str, db_path: pathlib.Path,
                  max_steps: int, budget_tokens: int, sem: asyncio.Semaphore,
                  temperature: float = 0.0, seed: int = 0,
                  extra_params: dict[str, Any] | None = None) -> dict[str, Any]:
    async with sem:
        env = ShopSimEnv(task, workdir=db_path.parent)
        store = SQLiteEventStore(str(db_path / f"{task.id}_{uuid.uuid4().hex[:6]}.db"))
        cfg = KernelConfig(max_steps=max_steps, budget_tokens=budget_tokens, temperature=temperature,
                           max_tokens=512, budget_cost_usd=1.0, clock_seed=seed,
                           extra_params=extra_params or {})
        kernel = Kernel(store, client, env.registry, ContextAssembler(), cfg,
                        workdir=db_path, agent_hooks=None)
        t0 = time.perf_counter()
        run_id = await kernel.run(env.observation, agent_name="shopsim-cs", agent_version="v0",
                                  model=model, system_prompt=env.system_prompt)
        approvals = 0
        while approvals < 3:
            st = fold(await store.load(run_id))
            if st.status != "waiting_approval":
                break
            await kernel.approve(run_id, granted=True, note="eval 自动批准（模拟人工在环）")
            await kernel.resume(run_id)
            approvals += 1
        state = fold(await store.load(run_id))
        outcome = env.evaluate()
        elapsed = time.perf_counter() - t0
        rec = {"task_id": task.id, "category": task.category, "difficulty": task.difficulty,
               "success": outcome.success, "status": state.status, "steps": state.step,
               "tokens": state.tokens_used, "cached_tokens": state.cached_tokens,
               "cost_usd": state.cost_usd, "latency_s": round(elapsed, 2),
               "approvals": approvals, "failure_reason": state.failure_reason,
               "failed_checks": outcome.detail["failed"], "run_id": str(run_id)}
        events = await store.load(run_id)
        rec["n_events"] = len(events)
        env.close()
        return rec


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    if args.split == "holdout" and not os.environ.get("HELM_RELEASE_TOKEN"):
        raise SystemExit("保留集只能通过 `helm release` 读取（需要 HELM_RELEASE_TOKEN）")
    tasks = load_tasks(args.split, limit=args.limit)
    outdir = pathlib.Path(args.workdir)
    outdir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatClient(args.base_url, args.api_key, timeout_s=args.timeout)
    sem = asyncio.Semaphore(args.concurrency)
    all_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    per_task_runs: dict[str, list[bool]] = {t.id: [] for t in tasks}
    for rep in range(args.repeat):
        recs = await asyncio.gather(*[
            run_one(t, client, args.model, outdir, args.max_steps, args.budget_tokens, sem,
                    temperature=args.temperature, seed=args.seed + rep,
                    extra_params=args.extra_params_parsed)
            for t in tasks])
        for r in recs:
            r["repeat"] = rep
            per_task_runs[r["task_id"]].append(r["success"])
        all_records.extend(recs)
        ok = sum(r["success"] for r in recs) / max(len(recs), 1)
        print(f"repeat {rep}: pass@1={ok:.3f} ({sum(r['success'] for r in recs)}/{len(recs)})", flush=True)
    await client.close()

    n = len(all_records)
    succ = sum(1 for r in all_records if r["success"])
    p1 = succ / n if n else 0.0
    ci = rate_ci(succ, n)
    runs_matrix = [per_task_runs[t.id] for t in tasks]
    by_diff: dict[int, dict[str, Any]] = {}
    for d in (1, 2, 3):
        subset = [r for r in all_records if r["difficulty"] == d]
        if subset:
            by_diff[d] = {"n": len(subset), "success_rate": sum(r["success"] for r in subset) / len(subset)}
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in all_records}):
        subset = [r for r in all_records if r["category"] == cat]
        by_cat[cat] = {"n": len(subset), "success_rate": sum(r["success"] for r in subset) / len(subset)}
    metrics = {
        "pass@1": p1,
        "pass@1_ci95": list(ci),
        f"pass^{args.repeat}": pass_at_k(runs_matrix),
        f"pass@{args.repeat}": pass_power_k(runs_matrix),
        "n_runs": n,
        "n_tasks": len(tasks),
        "repeat": args.repeat,
        "by_difficulty": by_diff,
        "by_category": by_cat,
        "avg_tokens": statistics.mean([r["tokens"] for r in all_records]) if all_records else 0,
        "avg_cached_tokens": statistics.mean([r["cached_tokens"] for r in all_records]) if all_records else 0,
        "avg_cost_usd": statistics.mean([r["cost_usd"] for r in all_records]) if all_records else 0,
        "avg_latency_s": statistics.mean([r["latency_s"] for r in all_records]) if all_records else 0,
        "p95_latency_s": sorted(r["latency_s"] for r in all_records)[int(0.95 * (n - 1))] if n else 0,
        "avg_steps": statistics.mean([r["steps"] for r in all_records]) if all_records else 0,
        "total_approvals": sum(r["approvals"] for r in all_records),
        "wall_clock_s": round(time.perf_counter() - t_start, 1),
        "status_counts": {s: sum(1 for r in all_records if r["status"] == s)
                          for s in {r["status"] for r in all_records}},
    }
    config = {"split": args.split, "model": args.model, "base_url": args.base_url,
              "repeat": args.repeat, "max_steps": args.max_steps, "limit": args.limit,
              "temperature": args.temperature, "concurrency": args.concurrency,
              "budget_tokens": args.budget_tokens, "seed": args.seed,
              "extra_params": args.extra_params_parsed}
    raw_path = pathlib.Path(args.raw_log)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    path = write_result(args.out, metrics, config, seed=0, allow_dirty=args.allow_dirty,
                        extra={"raw_log": str(raw_path)})
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("by_category",)}, ensure_ascii=False, indent=2))
    print("结果写入", path)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "holdout"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="local-7b")
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--budget-tokens", type=int, default=48000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="采样温度；训练数据构建用 0.7 提高轨迹多样性（飞轮需要成功/失败配对）")
    ap.add_argument("--seed", type=int, default=0, help="基础随机种子；第 k 次重复用 seed+k")
    ap.add_argument("--extra-params", default="{}",
                    help='透传给端点的额外请求参数 JSON，如 \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--workdir", default="runs/shopsim_eval")
    ap.add_argument("--out", default="experiments/E_baseline/shopsim_val.json")
    ap.add_argument("--raw-log", default="experiments/E_baseline/shopsim_val.jsonl")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    args.extra_params_parsed = json.loads(args.extra_params) if args.extra_params else {}
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
