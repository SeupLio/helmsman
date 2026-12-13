"""从 ShopSim 评测产物构建 SFT/DPO 数据（E11），并做去泄漏检查。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.envs.shopsim.tasks import load_tasks  # noqa: E402
from helmsman.envs.shopsim.tools import POLICY_PATH  # noqa: E402
from helmsman.flywheel.build_data import build_from_eval_dir, leakage_check  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="runs/shopsim_train_eval")
    ap.add_argument("--results", default="experiments/shopsim/train_1p5b.jsonl")
    ap.add_argument("--out", default="experiments/E11")
    a = ap.parse_args()
    forbidden = {t.id for split in ("val", "holdout") for t in load_tasks(split)}
    held = [t for split in ("val", "holdout") for t in load_tasks(split)]
    report = build_from_eval_dir(a.eval_dir, a.results, POLICY_PATH.read_text(encoding="utf-8"),
                                 a.out, exclude_task_ids=forbidden,
                                 exclude_text=" ".join(t.instruction for t in held))
    leak = leakage_check(pathlib.Path(a.out) / "sft.jsonl", forbidden)
    report["leakage"] = leak
    pathlib.Path(a.out, "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "task_ids"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
