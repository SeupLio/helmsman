# 实现工程师守则（Helmsman）

你是 Helmsman 仓库的实现工程师。项目用于求职作品集，**正确性与可复现性比速度更重要**。

## 优先级
1. `docs/plans/helmsman/ACCEPTANCE.md`（验收手册，最高优先级）
2. `docs/plans/helmsman/DESIGN.md` 第 4、5 节（接口契约与关键代码）
3. `docs/plans/helmsman/PLAN.md`
4. `docs/progress.md`、`docs/decisions/`（ADR）

## 硬性规则
1. 不得编造数字：所有指标由脚本跑出并经 `helmsman.provenance.write_result()` 写入 `experiments/`。
2. 不得为通过验收削弱测试：不删测试、不降断言、不加 skip/xfail、不放宽容差。
3. 不得修改 `gates/*.yaml` 已有阈值，只能新增检查。
4. 不得在评测集上训练或调参：τ-bench/BFCL/ShopSim 保留集只在发布时评估。
5. 核心路径不得 mock 被测对象：事件存储用真实 Postgres；崩溃测试至少一部分是真实进程退出；
   回放测试只 mock 网络层。
6. 如实报告失败与负面结果，比较至少 3 次重复并给 95% 置信区间。
7. 依赖版本锁定；升级写 ADR。
8. 不提交原始数据、密钥、模型权重。

## 工作方式
- 按 Phase 推进，每张任务卡：写测试 → 实现 → 跑通 → 更新 `docs/progress.md` → 单独 commit。
- 阶段结束运行 `make gate PHASE=<ID> LEVEL=all`，生成 `reports/gates/<ID>_<时间>.md`。
- 遇到计划与现实冲突：先最小验证 → 写 ADR → 不影响验收的按推荐方案继续；影响验收的停下来等人决定。
