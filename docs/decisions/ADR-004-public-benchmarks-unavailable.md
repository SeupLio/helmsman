# ADR-004：公开基准（τ-bench / BFCL）的接入与替代

## 背景
计划书要求接入 τ-bench retail 与 BFCL 官方评测脚本。初始环境限制：
- `github.com`、`go.dev`、`zenodo.org` 不可达（连接超时/被重置）；
- `kuairand.com` 与 `hf-mirror.com` 可达。

τ-bench 的代码与数据托管在 GitHub，无法获取官方脚本与版本号。
BFCL 的数据集镜像在 HF（`gorilla-llm/Berkeley-Function-Calling-Leaderboard`），后续确认可达。

## 决定
1. **BFCL v3 base 已接入**（2026-12-13 更新）：从 HF 镜像拉取官方任务与 `possible_answer`，
   覆盖 `simple`(400) / `multiple`(200) / `parallel`(200) / `parallel_multiple`(200) /
   `irrelevance`(240)，共 1240 条，见 `src/helmsman/bench/bfcl.py` 与 `experiments/bfcl/`。
   - 评分器是官方 AST 检查器的**重实现子集**（不是官方代码），prompt 用模型自己的 chat template；
   - 因此分数**不能**与公开榜单对齐，只能用于同环境横向对比与回归。
2. **τ-bench 仍未接入**：官方脚本不可达，且它需要零售环境的执行式评分，成本高。
3. **主评测环境仍是 ShopSim**（180 任务，100/50/30 三段拆分），因为它是唯一能给
   “检查器客观 + 保留集受控 + 可训练”三者同时成立的本地环境。
4. 报告里不出现任何 τ-bench 数字；BFCL 数字明确标注口径与覆盖范围。

## 影响
- H0 的“公开基准分数”改为“BFCL v3 base 五类 + 口径说明”，不再标记为未完成；
- G-H5 的“τ-bench 最终分”仍改为“ShopSim 保留集一次性评测”；
- 面试时如实说明：BFCL 是第三方任务与标准答案，但评分与提示词是我们的适配层；
  ShopSim 是自建环境，内部效度强、外部效度弱。
