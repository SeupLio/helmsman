# E10 AutoResearch：KuaiRand 推荐实验

## 数据
KuaiRand-1K 真实曝光日志（通过 HF 镜像获取 `valeriol29/KuaiRand-Star` 的 `1k` 子集）：

| 项目 | 值 |
|---|---|
| 总样本 | 11,756,073 |
| 训练 / 验证 / 测试 | 9,404,864 / 1,175,604 / 1,175,605 |
| 切分方式 | 按 `time_ms` 全局时间排序后 80/10/10 |
| 视频词表 | 只用训练段构建（top 200k，其余 UNK） |
| 行为序列 | 最近 20 次**点击**，且只使用当前曝光之前的点击 |
| CTR | 训练 0.3791 / 验证 0.3710 / 测试 0.3709 |

## 基线（3 seeds）
见 `baselines.json` 的 `summary`；原始逐次结果在 `baselines_raw.jsonl`。
- 单次训练约 **6.6 GPU 分钟**（A100-80GB，3 epochs，batch 1024）。
- DIN val/test GAUC ≈ 0.9825–0.9828；DCN-v2 略高（以结果文件为准）。

> 注意：验证与测试 GAUC 几乎相同，说明模型主要依赖用户/物品 ID 的记忆；
> 这会让不同方法之间的差异很小——这是数据口径导致的真实结论，不是实现问题。

## Harness 约束
- 白名单：`configs/recsys/*.yaml`、`recsys/model.py`、`recsys/features.py`；
- 每次实验先 py_compile + 1% 数据冒烟，坏补丁不计入 GPU 预算；
- 按实测 GPU 分钟累计预算，超预算停止；
- 测试集隔离：训练进程不加载 test 分片，只有人工 `make final-eval` 能评估。

## 复现
```bash
python scripts/build_kuairand.py --out data/kuairand_1k.npz
python scripts/run_recsys_baselines.py --seeds 0 1 2
python scripts/run_autoresearch.py --method agent --budget-min 12
python scripts/final_eval.py --method agent --seeds 0 1 2   # 人工触发，唯一读测试集入口
```
