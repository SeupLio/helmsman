"""跑 DIN / DCN-v2 基线：3 个种子，输出 val/test 指标与方差（E10 基线）。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from helmsman.apps.autoresearch.recsys.data import load_npz  # noqa: E402
from helmsman.apps.autoresearch.recsys.train import load_config, train_one  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/data_disk_2/lipeishuo/data/kuairand_1k.npz")
    ap.add_argument("--configs", nargs="+", default=["configs/recsys/din.yaml", "configs/recsys/dcnv2.yaml"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-gpu-minutes", type=float, default=25.0)
    ap.add_argument("--out", default="experiments/E10/baselines.json")
    ap.add_argument("--raw", default="experiments/E10/baselines_raw.jsonl")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_npz(args.data)
    results = []
    raw = pathlib.Path(args.raw)
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("a", encoding="utf-8") as f:
        for cfg_path in args.configs:
            for seed in args.seeds:
                cfg, _ = load_config(cfg_path)
                t0 = time.time()
                res = train_one(data, cfg, seed, device, args.max_gpu_minutes, eval_test=True,
                                log=lambda s: print(s, flush=True))
                res["config_path"] = cfg_path
                res["wall_s"] = round(time.time() - t0, 1)
                results.append(res)
                f.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                f.flush()
    summary: dict[str, dict[str, float]] = {}
    for cfg_path in args.configs:
        subset = [r for r in results if r["config_path"] == cfg_path]
        key = subset[0]["model_type"]
        for split in ("val", "test"):
            for metric in ("gauc", "auc", "logloss"):
                vals = [r[split][metric] for r in subset]
                summary[f"{key}_{split}_{metric}"] = float(np.mean(vals))
                summary[f"{key}_{split}_{metric}_std"] = float(np.std(vals, ddof=0))
        summary[f"{key}_gpu_minutes"] = float(np.mean([r["gpu_minutes"] for r in subset]))
        summary[f"{key}_params"] = float(subset[0]["params"])
    metrics = {"summary": summary, "n_seeds": len(args.seeds), "device": str(device),
               "results": [{"model": r["model_type"], "seed": r["seed"], "val": r["val"],
                            "test": r.get("test"), "gpu_minutes": r["gpu_minutes"]} for r in results]}
    config = {"data": args.data, "configs": args.configs, "seeds": args.seeds,
              "max_gpu_minutes": args.max_gpu_minutes, "split": "time_based 80/10/10"}
    path = write_result(args.out, metrics, config, seed=0, extra={"raw": str(raw)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("写入", path)


if __name__ == "__main__":
    main()
