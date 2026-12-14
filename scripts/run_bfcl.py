"""跑 BFCL v3 base 五类：真实模型 × 官方任务 × 官方标准答案。

用法（服务器上）：
    python scripts/run_bfcl.py --model local-1.5b --base-url http://127.0.0.1:19555/v1 \
        --out experiments/bfcl/base_1p5b.json --raw-log experiments/bfcl/base_1p5b.jsonl

数据目录优先级：--data-dir > $HELM_BFCL_DIR > data/bfcl。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.bench.bfcl import CATEGORY_FILES, load_samples, run_bfcl, summarize  # noqa: E402
from helmsman.eval.stats import rate_ci  # noqa: E402
from helmsman.llm.gateway import OpenAICompatClient  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402

DEFAULT_DATA = pathlib.Path("/mnt/data_disk_2/lipeishuo/data/bfcl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--categories", default="simple,multiple,parallel,parallel_multiple,irrelevance")
    ap.add_argument("--limit-per-category", type=int, default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:19555/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="local-1.5b")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--extra-params", default="{}",
                    help='透传给端点的额外请求参数 JSON，如 \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    ap.add_argument("--out", default="experiments/bfcl/base.json")
    ap.add_argument("--raw-log", default="experiments/bfcl/base.jsonl")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    a.extra_params_parsed = json.loads(a.extra_params) if a.extra_params else {}

    data_dir = a.data_dir or os.environ.get("HELM_BFCL_DIR") or str(DEFAULT_DATA)
    cats = [c.strip() for c in a.categories.split(",") if c.strip()]
    missing = [c for c in cats if c not in CATEGORY_FILES]
    if missing:
        raise SystemExit(f"未知类别: {missing}")
    data_dir = pathlib.Path(data_dir)
    if not (data_dir / CATEGORY_FILES[cats[0]][0]).exists():
        raise SystemExit(f"BFCL 数据不存在: {data_dir}（先跑 scripts/fetch_bfcl.py 或设置 HELM_BFCL_DIR）")

    t0 = time.perf_counter()
    samples = load_samples(data_dir, cats, a.limit_per_category)
    print(f"加载 {len(samples)} 条样本，类别: {cats}", flush=True)
    records = asyncio.run(_run(samples, a))
    metrics = summarize(records)
    n, succ = metrics["n"], sum(r["success"] for r in records)
    metrics["ci95"] = list(rate_ci(succ, n))
    metrics["wall_clock_s"] = round(time.perf_counter() - t0, 1)
    for v in metrics["by_category"].values():
        v["ci95"] = list(rate_ci(round(v["accuracy"] * v["n"]), v["n"]))

    raw = pathlib.Path(a.raw_log)
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    config = {"benchmark": "BFCL_v3_base", "categories": cats, "model": a.model,
              "base_url": a.base_url, "limit_per_category": a.limit_per_category,
              "max_tokens": a.max_tokens, "temperature": 0.0, "concurrency": a.concurrency,
              "data_dir": str(data_dir), "scoring": "ast_reimpl_v1",
              "extra_params": a.extra_params_parsed}
    path = write_result(a.out, metrics, config, seed=0, allow_dirty=a.allow_dirty,
                        extra={"raw_log": str(raw)})
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_category"},
                     ensure_ascii=False, indent=2))
    for cat, v in metrics["by_category"].items():
        print(f"{cat:18s} n={v['n']:4d} acc={v['accuracy']:.3f} errors={v['errors']}")
    print("结果写入", path)


async def _run(samples, a) -> list[dict]:
    client = OpenAICompatClient(a.base_url, a.api_key, timeout_s=a.timeout)
    wrapped = _ExtraParamsClient(client, a.extra_params_parsed)
    try:
        return await run_bfcl(samples, wrapped, a.model, a.concurrency, a.max_tokens)
    finally:
        await client.close()


class _ExtraParamsClient:
    """在请求上追加服务端专用参数（如 chat_template_kwargs），不改评分逻辑。"""

    def __init__(self, inner, extra: dict) -> None:
        self.inner = inner
        self.extra = extra or {}

    async def complete(self, req):
        if self.extra:
            req = req.model_copy(update={"params": {**req.params, **self.extra}})
        return await self.inner.complete(req)


if __name__ == "__main__":
    main()
