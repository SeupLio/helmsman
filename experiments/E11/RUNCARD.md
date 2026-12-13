# Run card：E11 数据飞轮 SFT（ShopSim 成功轨迹 → LoRA）

- **基准**：自建 ShopSim 训练集 60 任务 × 1 次（T3），成功轨迹 12 条；
  验证集 50 任务 × 1 次做配对比较
- **评分**：ShopSim 检查器（只看数据库最终状态）
- **被测系统**：`scripts/train_sft.py`（LoRA r=8，只对 assistant turn 计 loss，
  工具定义与线上一致）；推理用 `serving/local_server.py --adapter`
- **对照**：同一个 base 模型（无 adapter）在同一批验证任务上的结果
- **底座模型**：Qwen2.5-1.5B-Instruct
  解码：贪心，`temperature=0`，`max_tokens=512`，`max_steps=16`
- **重复次数**：验证集每条件 1 次；配对 bootstrap 10000 次
- **结果**（`experiments/E11/sft_eval.json` / `sft_eval_v2.json`）：
  - v1：60 任务 × 1 次，12 条轨迹 → 24 个样本，loss 0.366 → 0.158（19.5s）；
    验证 pass@1 **20% → 50%**，**+30pp**（95%CI 18–44pp，p<0.001，15 胜 0 负 35 平）
  - v2：100 任务 × 2 次、温度 0.7，40 条去重轨迹 → 39 个样本，loss 0.355 → 0.094；
    验证仍是 **50%**（+30pp，15 胜 0 负）——扩数据无额外提升，验证集饱和
  - DPO：只配出 **1 对**（同一任务成败由类别决定），未训练
- **成本**：单卡 A100，v1 训练 19.5s / v2 训练 59.8s；评测各约 80s
- **数据卫生**：训练任务 ID 与验证/保留集无交集；n-gram 重叠率 v1 17.5% / v2 28.4%
  （来自题面模板公共片段，任务 ID 无交集），见 `experiments/E11/build_report.json`、`v2/build_report.json`
- **原始轨迹**：`experiments/E11/sft.jsonl`、`experiments/shopsim/val_1p5b_lora*.jsonl`
- **已知局限**：
  1. 12 条与 40 条轨迹都停在 50%，提升幅度不能外推；
  2. DPO 只有 1 对、未训练；GRPO 未做；
  3. 只测了 1.5B，7B 的飞轮未做。
