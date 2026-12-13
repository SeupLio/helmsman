# ADR-004：公开基准（τ-bench / BFCL）不可达的替代方案

## 背景
计划书要求接入 τ-bench retail 与 BFCL 官方评测脚本。实际网络：
- `github.com`、`go.dev`、`zenodo.org` 不可达（连接超时/被重置）；
- `kuairand.com` 与 `hf-mirror.com` 可达（KuaiRand 数据通过 HF 镜像获取）。

τ-bench 与 BFCL 的代码与数据都托管在 GitHub，无法获取官方脚本与版本号。

## 决定
1. **主评测环境改为 ShopSim**：自建 180 个任务（100 训练 / 50 验证 / 30 保留），
   检查器只看数据库最终状态，oracle 与变异解全部由生成器验证（见 `_build_report.json`）。
   训练/验证/保留三段固定拆分，保留集只允许 `helm release` 读取。
2. 报告里**不出现**任何 τ-bench/BFCL 数字；不伪造“与公开报告同量级”的对比。
3. 预留接入层：`bench/` 目录与 `scripts/run_shopsim_eval.py` 的评测接口保持一致，
   网络恢复后按官方 README 接入即可（需重新录制基线，不改运行时）。

## 影响
- H0 的“公开基准分数”报告项标记为**未完成（外部条件限制）**，不设假数字；
- G-H5 的“τ-bench 最终分”改为“ShopSim 保留集一次性评测”，其余统计要求（≥3 次重复、95% CI）不变；
- 面试时如实说明：评测环境是自建的，重点在“检查器客观、拆分无泄漏、保留集受控”。
