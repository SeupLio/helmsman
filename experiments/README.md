# 实验索引

| 实验 | 内容 | 状态 | 位置 |
|---|---|---|---|
| E1 | 崩溃恢复与幂等 | ✅ 完成 | `experiments/E1/quick.json` |
| E2 | 确定性回放 | ✅ 测试覆盖 | `tests/core/test_replay.py` |
| E3 | 上下文压缩对比 | ⏳ 待模型评测批次 | `tests/context/` |
| E4 | 缓存友好排布 | ⏳ 与 E5 同批 | `tests/core/test_assembler.py` |
| E5 | 前缀亲和调度 | ✅ L1 / ⏳ 压测 | `experiments/E5/README.md` |
| E6 | 推理优化（量化/投机） | ⏳ vLLM 受限 | — |
| E7 | 难度路由与 bandit | ✅ L1 | `tests/serving/test_routing.py` |
| E8 | 失败归因 | ✅ 规则版 / ⏳ 人工标注 | `src/helmsman/obs/attribution.py` |
| E9 | 自进化 | ✅ 逻辑 / ⏳ 端到端 | `tests/evolve/` |
| E10 | AutoResearch | ✅ 基线 / ⏳ 三方法对照 | `experiments/E10/` |
| E11 | 数据飞轮 | ✅ SFT v1/v2 / ⏳ DPO、GRPO | `experiments/E11/README.md` |
| E12 | 注入防护 | ✅ 1.5B/7B/9B 真实 ASR | `experiments/E12/README.md` |
| E13 | 负载、并发与故障注入 | ✅ 完成（2026-12-19） | `experiments/E13/load.json`、`experiments/E13/RUNCARD.md` |

## 统计口径
- 所有比较至少 3 次重复；成功率差异用配对 bootstrap（10000 次）给 95% CI；
- 报 pass^k 而不只是 pass@1；
- 每个结果文件带 `provenance`（git commit / seed / config hash / 命令 / 时间）。
