"""预处理 KuaiRand-1K：按时间切分并构建行为序列，输出 npz。"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.apps.autoresearch.recsys.data import load_and_prepare  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="/mnt/data_disk_2/lipeishuo/data/kuairand/1k/events/train/0000.parquet")
    ap.add_argument("--out", default="data/kuairand_1k.npz")
    ap.add_argument("--max-items", type=int, default=200_000)
    args = ap.parse_args()
    data = load_and_prepare(args.events, args.out, max_items=args.max_items)
    print(json.dumps(data.meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
