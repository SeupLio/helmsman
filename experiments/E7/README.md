# E7：双档（1.5B / 7B）真实路由帕累托

不是合成实验：每个点都来自同一批验证任务在两个真实模型上的运行结果。

## 设置

- 小档：Qwen2.5-1.5B-Instruct（本地 OpenAI 兼容服务，`experiments/shopsim/val_1p5b.jsonl`）
- 大档：Qwen2.5-7B-Instruct-AWQ（同服务实现，4bit 权重，`experiments/shopsim/val_7b.jsonl`）
- 路由器：`helmsman.routing.difficulty`（任务文本哈希嵌入 + 指令长度 + 步数估计 + kNN 历史成功率，
  逻辑回归 + sigmoid 校准），只用**训练集** 60 个任务的小档真实成败拟合；
- 验证集 50 个任务，两档各跑 1 次（小档取 2 次重复的逐任务均值，成本同理）；
- 成本是公开价目表的影子价格（`src/helmsman/llm/pricing.py`：local-1.5b 0.015/0.03，local-7b 0.06/0.12 USD per 1M tokens），
  不是真实账单。

## 结果（`pareto.json`）

| 策略 | 质量（pass@1） | 平均成本/任务 | 小档占比 |
|---|---|---|---|
| 全走小档 | 20% | 3.76e-5 | 100% |
| 全走大档 | 50% | 1.63e-4 | 0% |
| 学习路由器（阈值 0.2） | 50% | **1.42e-4** | 22% |
| Oracle（逐任务选最便宜且成功的档） | 50% | 7.64e-5 | — |

结论：在质量不下降（相对全走大档）的约束下，路由器把 **12.9%** 的调用切给小档；
距离 oracle 还有明显差距（oracle 能省 53%），说明当前路由器只敢把最确定的任务下放，
这是**保守但安全**的工作点。质量上限是 50%（大档本身只成功一半），因此这组数据
不能说明“路由能提升质量”，只能说明“在同等质量下省成本”。

复现：

```bash
python scripts/run_routing_eval.py \
  --small-log experiments/shopsim/val_1p5b.jsonl \
  --large-log experiments/shopsim/val_7b.jsonl \
  --train-log experiments/shopsim/train_1p5b.jsonl \
  --out experiments/E7/pareto.json
```
