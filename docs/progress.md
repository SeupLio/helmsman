# 进度记录

> 规则：每张任务卡完成即记录日期、关键结果、遇到的问题；数字必须能在 `experiments/` 找到来源。

## Phase 0（2026-12-13）

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-0.1 仓库骨架 | ✅ | `make test` / `make lint` | 127 个测试通过；ruff + mypy(strict) 全绿 |
| H-0.2 基础设施 | ✅（替代） | `make up && make health` | pgserver 起的真实 Postgres + 本地观测台；无 docker，见 ADR-002 |
| H-0.3 LLM 冒烟 | ✅ | `make smoke` | 进程内假端点完成一次带工具调用的请求；真实端点可通过 `HELM_SMOKE_URL` 复用 |
| H-0.4 公开基准 | ⚠️ 未完成（外部限制） | — | GitHub/zenodo 不可达，τ-bench/BFCL 无法获取，见 ADR-004；改用 ShopSim 三段拆分 |

## Phase 1a：执行内核

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-1.1 事件模型与存储 | ✅ | `tests/core/test_store.py`（真实 Postgres） | 并发 append 冲突抛 `ConcurrencyError`；幂等键唯一索引；fork 父子隔离 |
| H-1.2 状态折叠 | ✅ | `tests/core/test_state_props.py` | hypothesis 500 例：任意前缀折叠 + 增量 = 全量 |
| H-1.3 执行循环 | ✅ | `tests/core/test_kernel.py` | 超时/退避/取消；多工具单轮；非法参数回传模型 |
| H-1.4 断点恢复 | ✅ | `crash_inject.py` + `test_recovery.py` | 19 个事件边界 + 2 个最坏点（工具已生效未写完成）→ 成功率 100%，重复副作用 0 |
| H-1.5 LLM 网关与回放 | ✅ | `tests/core/test_replay.py` | 20 条轨迹回放 0 网络调用；篡改第 k 步 prompt → 分歧步 = k |
| H-1.10 CLI（部分） | ✅ | `helm run/resume/replay/show` | show 标出崩溃点（有请求无完成）与恢复点（时间跳跃 >3s） |

## Phase 1b：工具层与 ShopSim

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-1.6 分叉 | ✅ | `tests/core/test_fork.py` | 失败轨迹第 k 步换 prompt+脚本后成功；父 run 不变 |
| H-1.7 副作用分级 / Saga / 确认 | ✅ | `test_kernel.py::test_saga_*`、`test_recovery.py` | 三步可补偿按逆序补偿；未批准不执行；执行中崩溃 → uncertain |
| H-1.8 MCP Client | ⚠️ 部分 | `tools/mcp_client.py` | 依赖 `mcp` 包与公开 server，网络受限未做端到端；保留适配层 |
| H-1.9 ShopSim | ✅ | `tests/envs/test_shopsim.py`、`_build_report.json` | 180 任务（100/50/30）；oracle 100%；变异解 100% 被拒；随机 Agent 成功率 <5% |
| H-1.10 CLI（fork/approve） | ✅ | `helm fork` / `helm approve` | 演示脚本 `examples/fork_demo_fail.yaml` |

## Phase 2：上下文 / 记忆 / Skills / 多 Agent

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-2.1 分段排布 | ✅ | `test_assembler.py` | 20 轮内前缀指纹只在压缩点变化；易变内容扫描 |
| H-2.2 四种压缩 | ✅ | `tests/context/test_compaction.py` | 滑动窗口 / LLM 摘要 / 重要性保留 / 工具输出外置；外置后可 `read_offload` 取回 |
| H-2.3 三层记忆 | ✅ | `tests/memory/test_memory.py` | 50 条事实 recall@3 ≥0.9；冲突更新保留历史；遗忘；情景检索 |
| H-2.4 Skills 准出 | ✅ | `tests/skills` | 3 个坏 Skill（缺用例/schema 错/回归失败）全部被拦下；索引模式 token 显著更省 |
| H-2.5 子 Agent / 黑板 | ✅ | `tests/core/test_subagent.py` | 子 Agent 独立上下文只回传摘要；CAS 冲突检测 + 重试 |
| H-2.6 LangGraph 对照 | ❌ 未做 | — | 未安装 langgraph（网络/时间）；在报告中列为未完成项 |

## Phase 3：推理服务与路由

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-3.3 前缀亲和调度 | ✅ | `tests/serving/test_routing.py` | 同前缀稳定；超载跳转；删/加副本迁移 ≈1/n（±5%） |
| H-3.5 难度路由 | ✅ | 同上 | 训练/验证任务无重叠；简单任务走本地档；帕累托扫描 + 工作点选择 |
| H-3.6 在线 bandit | ✅ | 同上 | LinTS 累计后悔值低于固定阈值（分布漂移场景） |
| H-3.7 Go 网关 | ✅ | `scripts/go_test.sh` | 鉴权 / 令牌桶限流（误差 ≤5%）/ 计费对账 / Postgres 或 JSONL 日志 / `/metrics` |
| H-3.1/3.2/3.4 压测与消融 | ⏳ 部分 | `experiments/E5` | vLLM 与 transformers 5.x 冲突 + 大包下载中断；已有 transformers + 前缀 KV 缓存服务与真实 TTFT/cached_tokens |

## 真实模型评测（2026-12-13）

| 项 | 结果 | 来源 |
|---|---|---|
| ShopSim 验证集 50 任务 × 2 次（Qwen2.5-1.5B） | pass@1 = 20%；难度 1/2/3 = 33%/25%/0% | `experiments/shopsim/val_1p5b.json` |
| 平均 token / 延迟 | 2405 tokens、4.9s，p95 11.4s | 同上 |
| 现象 | 平均步数 1.2：模型常直接回答而不调用工具 | `val_1p5b.jsonl` |
| 随机搜索（同空间同预算） | 最佳 val GAUC 0.98292（dcnv2, emb32, cross1） | `experiments/E10/search_random_s0.json` |

## Phase 4：可观测 / 归因 / 护栏

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-4.1 span 树 | ✅ | `tests/obs` | run/step/llm/tool 四级；GenAI 属性；本地 viewer + `/metrics` |
| H-4.2 成本记账 | ✅ | `tests/obs` | 价目表 + cached 折扣；与网关日志对账函数（阈值 2%） |
| H-4.3 失败归因 | ✅ 规则版 / ⏳ LLM judge | `tests/obs`、`helm label` | 类别体系 + 首错步；混淆矩阵函数；人工标注工具可中断续标 |
| H-4.4 安全护栏 | ✅ | `tests/obs` | spotlighting + 规则检测 + 高风险降级只读；攻击样本集生成器 |
| H-4.6 看板 | ✅（替代） | `obs/server.py` `/dashboard` | 成功率/成本/p95 TTFT/缓存命中/工具错误分布 |

## Phase 5–7

| 卡 | 状态 | 说明 |
|---|---|---|
| H-5.x 自进化 | ✅ 逻辑与单测 | 拆分/把关/灰度/保留集访问日志齐全；端到端多轮进化待模型评测产出后运行 |
| H-6.1/6.2 推荐基线 + harness | ✅ | KuaiRand-1K 时间切分；DIN/DCN-v2 3 seeds；白名单/冒烟/预算/血缘 |
| H-6.3/6.4/6.5 | ⏳ | 测试集隔离已实现；20 张方法卡片已生成；同预算对比待跑 |
| H-7.1 轨迹→SFT/DPO | ✅ | 去重 + 去泄漏 + n-gram 重叠报告 |
| H-7.2/7.3 训练 | ⏳ | 依赖 ShopSim 评测产出成功轨迹；GRPO 未开始（如实报告） |
