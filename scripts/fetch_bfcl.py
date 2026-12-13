"""下载 BFCL v3 base 五类任务与官方标准答案（HF 数据集，Apache-2.0）。

    HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_bfcl.py --out data/bfcl

只下评测需要的文件（约 7.5MB），不拉 multi_turn / live / exec，避免大文件。
"""
from __future__ import annotations

import argparse
import pathlib

from huggingface_hub import hf_hub_download

REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
FILES = [
    "BFCL_v3_simple.json", "BFCL_v3_multiple.json", "BFCL_v3_parallel.json",
    "BFCL_v3_parallel_multiple.json", "BFCL_v3_irrelevance.json",
    "possible_answer/BFCL_v3_simple.json", "possible_answer/BFCL_v3_multiple.json",
    "possible_answer/BFCL_v3_parallel.json",
    "possible_answer/BFCL_v3_parallel_multiple.json",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bfcl")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f, local_dir=str(out))
        print("ok", p)


if __name__ == "__main__":
    main()
