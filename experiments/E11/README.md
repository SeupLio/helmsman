# E11 数据飞轮

## 已完成
- 轨迹 → SFT：成功轨迹（客观检查器判定）转 Qwen 风格 messages（system/user/assistant tool_calls/tool）；
- 轨迹 → DPO：同一任务“成功 vs 失败”配成偏好对；
- 去重：同一任务保留“成功且轮数最少”的轨迹；
- 去泄漏：训练任务 ID 与验证/保留集无交集；输出 n-gram 重叠率（本次 17.5%，来自题面模板的
  公共片段，任务 ID 无交集，见 `build_report.json` / `sft_eval.json`）；
- **真实训练与前后对比（2026-12-13）**：
  - **v1**：训练集 60 任务 × 1 次，1.5B 成功 12 条轨迹 → 24 个 assistant turn 训练样本；
    LoRA r=8，9.2M 可训练参数，3 epochs，loss 0.366 → 0.158，训练 19.5s；
    同一验证集 50 任务配对比较：pass@1 **20% → 50%**（+30pp，95%CI 18–44pp，p<0.001，15 胜 0 负 35 平）。
  - **v2（扩数据）**：训练集 100 任务 × 2 次、温度 0.7（200 条轨迹），成功 79 条 → 去重后 40 条
    → 39 个训练样本；loss 0.355 → 0.094；配对比较仍是 **50%**（+30pp，15 胜 0 负），
    见 `sft_eval_v2.json`。结论：验证集对 1.5B 的可解上限约 50%（与 7B 持平），瓶颈是任务类型。
- 结论边界：12 条轨迹就能到 50%，说明提升主要来自“学会按工具协议调用 + 少绕弯”；
  扩到 40 条没有额外收益，不能说明“数据越多越好”。

## 未完成（如实标注）
- DPO 只配出 **1 对**：100 任务 × 2 次采样后，同一任务的成功与否由类别决定，温度不改变结局，
  配不出足够的偏好对，**未训练**；
- GRPO：未开始；
- 7B 上的飞轮未做。

## 复现
```bash
# 1) 训练集评测（产出轨迹库 + 逐条结果）
python scripts/run_shopsim_eval.py --split train --limit 60 --repeat 1 \
  --model local-1.5b --base-url http://127.0.0.1:19555/v1 --concurrency 1 \
  --workdir runs/shopsim_train_eval \
  --out experiments/shopsim/train_1p5b.json --raw-log experiments/shopsim/train_1p5b.jsonl

# 2) 构建 SFT 数据（去重/去泄漏）
python scripts/build_flywheel.py --eval-dir runs/shopsim_train_eval \
  --results experiments/shopsim/train_1p5b.jsonl --out experiments/E11

# 3) LoRA 训练
python scripts/train_sft.py --data experiments/E11/sft.jsonl \
  --out models/Qwen2.5-1.5B-ShopSim-LoRA --epochs 3

# 4) 起带 adapter 的服务（端口 19556），再跑验证集
python -m helmsman.serving.local_server --model models/Qwen2.5-1.5B-Instruct \
  --adapter models/Qwen2.5-1.5B-ShopSim-LoRA --port 19556
python scripts/run_shopsim_eval.py --split val --limit 50 --repeat 1 \
  --model local-1.5b-lora --base-url http://127.0.0.1:19556/v1 --concurrency 1 \
  --workdir runs/shopsim_lora_eval \
  --out experiments/shopsim/val_1p5b_lora.json --raw-log experiments/shopsim/val_1p5b_lora.jsonl

# 5) 配对比较
python scripts/compare_paired.py --before-log experiments/shopsim/val_1p5b_base_r1.jsonl \
  --after-log experiments/shopsim/val_1p5b_lora.jsonl --out experiments/E11/sft_eval.json
```
