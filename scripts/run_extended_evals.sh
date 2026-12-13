#!/usr/bin/env bash
# 扩展评测（评测方案 v3 的“重复与置信区间 / 保留集 / 飞轮数据扩充”）：
#   1) 验证集 50 任务 × 3 次（1.5B / 7B），报告 pass^1、pass^3 与配对 CI；
#   2) 保留集 30 任务 × 1 次（1.5B / 7B），只能通过 HELM_RELEASE_TOKEN 读取；
#   3) 训练集 100 任务 × 2 次、温度 0.7（1.5B），为 SFT 扩数据并产生 DPO 配对。
#
# 用法：bash scripts/run_extended_evals.sh
# 前置：本地 OpenAI 兼容端点已起（默认 19555=1.5B、19557=7B），git 工作区干净。
set -u
cd "$(dirname "$0")/.."

run() {
  echo "== $*"
  "$@" || echo "FAILED: $*"
}

mkdir -p runs/val_r3_1p5b runs/val_r3_7b runs/holdout_1p5b runs/holdout_7b runs/train_v2

run python scripts/run_shopsim_eval.py --split val --limit 50 --repeat 3 --seed 0 \
  --model local-1.5b --base-url http://127.0.0.1:19555/v1 --concurrency 1 \
  --workdir runs/val_r3_1p5b \
  --out experiments/shopsim/val_1p5b_r3.json --raw-log experiments/shopsim/val_1p5b_r3.jsonl

run python scripts/run_shopsim_eval.py --split val --limit 50 --repeat 3 --seed 0 \
  --model local-7b --base-url http://127.0.0.1:19557/v1 --concurrency 1 \
  --workdir runs/val_r3_7b \
  --out experiments/shopsim/val_7b_r3.json --raw-log experiments/shopsim/val_7b_r3.jsonl

HELM_RELEASE_TOKEN="${HELM_RELEASE_TOKEN:-release-2026-12-13}" \
run python scripts/run_shopsim_eval.py --split holdout --limit 30 --repeat 1 --seed 0 \
  --model local-1.5b --base-url http://127.0.0.1:19555/v1 --concurrency 1 \
  --workdir runs/holdout_1p5b \
  --out experiments/shopsim/holdout_1p5b.json --raw-log experiments/shopsim/holdout_1p5b.jsonl

HELM_RELEASE_TOKEN="${HELM_RELEASE_TOKEN:-release-2026-12-13}" \
run python scripts/run_shopsim_eval.py --split holdout --limit 30 --repeat 1 --seed 0 \
  --model local-7b --base-url http://127.0.0.1:19557/v1 --concurrency 1 \
  --workdir runs/holdout_7b \
  --out experiments/shopsim/holdout_7b.json --raw-log experiments/shopsim/holdout_7b.jsonl

run python scripts/run_shopsim_eval.py --split train --limit 100 --repeat 2 --seed 100 \
  --temperature 0.7 \
  --model local-1.5b --base-url http://127.0.0.1:19555/v1 --concurrency 1 \
  --workdir runs/train_v2 \
  --out experiments/shopsim/train_1p5b_t07.json --raw-log experiments/shopsim/train_1p5b_t07.jsonl

echo "ALL DONE"
