"""人工触发的最终评测：只在 `make final-eval` 时运行，读测试集。

用法：
  python scripts/final_eval.py --method agent --seeds 0 1 2
会读取 experiments/E10/search_<method>_s<seed>.json 的 best.params，生成配置，
用 3 个种子在测试集上评估，结果写 experiments/E10/final_<method>.json（带 provenance）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from helmsman.apps.autoresearch.search import to_yaml  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="agent")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--data", default="/mnt/data_disk_2/lipeishuo/data/kuairand_1k.npz")
    ap.add_argument("--max-gpu-minutes", type=float, default=15.0)
    a = ap.parse_args()
    search_files = sorted((ROOT / "experiments" / "E10").glob(f"search_{a.method}_s*.json"))
    if not search_files:
        raise SystemExit(f"没有找到 {a.method} 的搜索结果")
    best = json.loads(search_files[0].read_text(encoding="utf-8"))["best"]
    if best is None:
        raise SystemExit("搜索结果里没有最佳配置")
    params = best["params"]
    cfg = ROOT / "experiments" / "E10" / f"final_{a.method}.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(to_yaml(params), encoding="utf-8")
    results = []
    for seed in a.seeds:
        out = ROOT / "experiments" / "E10" / f"final_{a.method}_s{seed}.json"
        cmd = [sys.executable, "-m", "helmsman.apps.autoresearch.recsys.train", "--data", a.data,
               "--config", str(cfg), "--seed", str(seed), "--out", str(out), "--eval-test",
               "--max-gpu-minutes", str(a.max_gpu_minutes)]
        print("run", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        results.append(json.loads(out.read_text(encoding="utf-8")))
    gauc = [r["test"]["gauc"] for r in results]
    metrics = {"method": a.method, "params": params, "test_gauc_mean": float(np.mean(gauc)),
               "test_gauc_std": float(np.std(gauc)), "test_auc_mean": float(np.mean([r["test"]["auc"] for r in results])),
               "val_gauc_mean": float(np.mean([r["val"]["gauc"] for r in results])), "seeds": a.seeds}
    write_result(ROOT / "experiments" / "E10" / f"final_{a.method}.json", metrics,
                 {"method": a.method, "params": params, "seeds": a.seeds, "split": "time_based"},
                 seed=a.seeds[0], extra={"note": "人工触发，唯一读测试集的入口"})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
