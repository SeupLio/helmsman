"""把 baselines_raw.jsonl 聚合成 baselines.json（带 provenance），避免重跑训练。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from helmsman.provenance import write_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="experiments/E10/baselines_raw.jsonl")
    ap.add_argument("--out", default="experiments/E10/baselines.json")
    a = ap.parse_args()
    rows = [json.loads(line) for line in pathlib.Path(a.raw).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    results = []
    for r in rows:
        results.append({"model": r["model_type"], "seed": r["seed"], "val": r["val"],
                        "test": r.get("test"), "gpu_minutes": r["gpu_minutes"],
                        "params": r.get("params")})
    summary: dict[str, float] = {}
    for model in sorted({r["model_type"] for r in rows}):
        subset = [r for r in rows if r["model_type"] == model]
        for split in ("val", "test"):
            for metric in ("gauc", "auc", "logloss"):
                vals = [r[split][metric] for r in subset if r.get(split)]
                summary[f"{model}_{split}_{metric}"] = float(np.mean(vals))
                summary[f"{model}_{split}_{metric}_std"] = float(np.std(vals, ddof=0))
        summary[f"{model}_gpu_minutes"] = float(np.mean([r["gpu_minutes"] for r in subset]))
        summary[f"{model}_seeds"] = float(len(subset))
    metrics = {"summary": summary, "n_seeds": len({r["seed"] for r in rows}),
               "results": results, "n_runs": len(rows)}
    config = {"raw": a.raw, "models": sorted({r["model_type"] for r in rows}),
              "seeds": sorted({r["seed"] for r in rows}), "split": "time_based 80/10/10",
              "note": "由 baselines_raw.jsonl 聚合，未重新训练"}
    path = write_result(a.out, metrics, config, seed=0, extra={"raw": a.raw})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("写入", path)


if __name__ == "__main__":
    main()
