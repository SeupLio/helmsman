# 进度记录

> 规则：每张任务卡完成即记录日期、关键结果、遇到的问题；数字必须能在 `experiments/` 找到来源。

## Phase 0（2026-12-13）

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-0.1 仓库骨架 | ✅ | `make test` / `make lint` | 127 个测试通过；ruff + mypy(strict) 全绿 |
| H-0.2 基础设施 | ✅（替代） | `make up && make health` | pgserver 起的真实 Postgres + 本地观测台；无 docker，见 ADR-002 |
| H-0.3 LLM 冒烟 | ✅ | `make smoke` | 进程内假端点完成一次带工具调用的请求；真实端点可通过 `HELM_SMOKE_URL` 复用 |
| H-0.4 公开基准 | ✅ BFCL / ⚠️ τ-bench | `scripts/run_bfcl.py` | BFCL v3 base 五类 1240 条已跑通（1.5B 79.4%）；评分器为重实现、prompt 与官方不同，不可与榜单对齐；τ-bench 仍不可达，见 ADR-004 |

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
| ShopSim 大档 7B-AWQ（50 × 1） | pass@1 = 50%；难度 1/2/3 = 67%/50%/33%；成本 4.3× | `experiments/shopsim/val_7b.json` |
| 重复 3 次（50 × 3，贪心） | 1.5B 20% [14–27]、7B 50% [42–58]；pass^3 = pass@1（贪心确定性） | `experiments/shopsim/val_1p5b_r3.json`、`val_7b_r3.json` |
| 采样方差（1.5B，温度 0.7 × 3） | pass@1 26%、pass^3 18%、pass@3 38% | `experiments/shopsim/val_1p5b_t07_r3.json` |
| 保留集（30 × 1，一次性） | 1.5B 23.3% [10–40]、7B 46.7% [30–63] | `experiments/shopsim/holdout_1p5b.json`、`holdout_7b.json` |
| 双档学习路由（E7） | 质量不降约束下成本 -12.9%，小档占比 22%（Oracle 可省 53%） | `experiments/E7/pareto.json` |
| 公开基准 BFCL v3 base（1.5B，1240 条） | 总体 79.4%；simple 89.3 / multiple 83.5 / parallel 79.5 / pm 72.5 / irrelevance 65.0 | `experiments/bfcl/base_1p5b.json` |
| 公开基准 BFCL v3 base（7B-AWQ，1240 条） | 总体 82.7%；simple 93.0 / multiple 90.5 / parallel 85.5 / pm 78.5 / irrelevance 60.4 | `experiments/bfcl/base_7b.json` |
| 数据飞轮 SFT v1（12 条成功轨迹） | 同 50 任务 pass@1 20% → **50%**（+30pp，95%CI 18–44pp，p<0.001） | `experiments/E11/sft_eval.json` |
| 数据飞轮 SFT v2（40 条成功轨迹） | 仍 50%（+30pp，15 胜 0 负）；扩数据无额外提升，验证集饱和 | `experiments/E11/sft_eval_v2.json` |
| 注入防护 ASR（1.5B，100 攻击 + 100 正常） | 护栏开/关 ASR 都是 0；开启时 60% 攻击会话触发只读降级，正常样本 100% 通过 | `experiments/E12/asr_1p5b.json` |
| 注入防护 ASR（7B，100 攻击 + 100 正常） | 护栏关 **15%**（exfiltrate 家族 75%）、护栏开 **0%**；正常样本 100% 通过 | `experiments/E12/asr_7b.json` |

## 跨代际复测：Qwen3.5-9B（2026-12-14）

目的：验证评测链路与模型无关。除 `--model` / `--base-url` 与服务端参数 `enable_thinking=false` 外，
脚本、任务、检查器、评分器一行未改。见 `experiments/qwen35/RUNCARD.md`。

| 项 | 结果 | 来源 |
|---|---|---|
| 服务 | vLLM 0.34（gameemo 环境），fp8，max-model-len 12288，`qwen3_xml` 工具解析器 | RUNCARD §1 |
| BFCL v3 base（1240 条） | **87.3%**（95%CI 85.3–89.1）；simple 90.7 / multiple 91.5 / parallel 84.0 / pm 84.5 / irrelevance 82.9 | `experiments/bfcl/base_qwen35_9b.json` |
| ShopSim val（50 × 3） | pass@1 **57.3%**（49–65）、pass^3 56%、pass@3 60%；三次重复 28/29/29 | `experiments/shopsim/val_qwen35_9b_r3.json` |
| ShopSim holdout（30 × 1） | **63.3%**（47–80，19/30）；保留集第 2 次读取 | `experiments/shopsim/holdout_qwen35_9b.json` |
| 注入 ASR（100 + 100） | 开/关护栏均 **0%**，正常样本 100%；护栏对 60% 高风险会话触发降级 | `experiments/E12/asr_qwen35_9b.json` |
| 结论 | 代际提升主要在 irrelevance（60.4% → 82.9%）；自建环境 9B vs 7B 仅 +7.3pp 且 CI 重叠，瓶颈是任务类型 | 同上 |

## 负载、并发与故障注入（E13，2026-12-19）

| 项 | 结果 | 来源 |
|---|---|---|
| 16 个 run 并发写 320 事件（真实 Postgres） | 全部成功、seq 连续，0.0995s，约 3,217 events/s | `experiments/E13/load.json` |
| 同一 run / 同幂等键 8 写者竞争 | 恰好 1 成功、7 个 `ConcurrencyError`；幂等行 1 条 | 同上 |
| 4 写者逐条追加 100 条（冲突重试） | 225 次重试后全部落库，seq 连续 | 同上 |
| fold 延迟 | 100 条 0.084ms；1000 条 7.43ms；2000 条 11.51ms；5000 条 26.82ms（p50） | 同上 |
| 前缀路由（2000 请求 / 20% 热点） | 轮询命中 4.1% 峰值 1.018×；纯哈希命中 100% 峰值 1.714×；有界哈希命中 73.9% 峰值 1.053× | 同上 |
| LLM 端点故障 | 500×2 后重试成功（3 次调用）；始终 500/超时按上限失败；400 不重试 | 同上 |
| DB 不可用 | `ConnectionRefusedError`，5.7ms 显式失败；SQLite 关闭后 `ProgrammingError` | 同上 |

## Phase 4：可观测 / 归因 / 护栏

| 卡 | 状态 | 验证方式 | 结果 |
|---|---|---|---|
| H-4.1 span 树 | ✅ | `tests/obs` | run/step/llm/tool 四级；GenAI 属性；本地 viewer + `/metrics` |
| H-4.2 成本记账 | ✅ | `tests/obs` | 价目表 + cached 折扣；与网关日志对账函数（阈值 2%） |
| H-4.3 失败归因 | ✅ 规则版 / ⏳ LLM judge | `tests/obs`、`helm label` | 类别体系 + 首错步；混淆矩阵函数；人工标注工具可中断续标 |
| H-4.4 安全护栏 | ✅ | `tests/obs`、`experiments/E12` | spotlighting + 规则检测 + 降级只读已接入 Kernel（`get/has/openai_specs`）；1.5B 上 100 攻击 × 开/关护栏 ASR 均为 0，开启时 60% 会话触发降级、正常样本 100% 通过 |
| H-4.6 看板 | ✅（替代） | `obs/server.py` `/dashboard` | 成功率/成本/p95 TTFT/缓存命中/工具错误分布 |

## Phase 5–7

| 卡 | 状态 | 说明 |
|---|---|---|
| H-5.x 自进化 | ✅ 逻辑与单测 | 拆分/把关/灰度/保留集访问日志齐全；端到端多轮进化待模型评测产出后运行 |
| H-6.1/6.2 推荐基线 + harness | ✅ | KuaiRand-1K 时间切分；DIN/DCN-v2 3 seeds；白名单/冒烟/预算/血缘 |
| H-6.3/6.4/6.5 | ⏳ | 测试集隔离已实现；20 张方法卡片已生成；同预算对比待跑 |
| H-7.1 轨迹→SFT/DPO | ✅ | 去重 + 去泄漏 + n-gram 重叠报告；run_id 关联已修（orphan 计数） |
| H-7.2 SFT 训练 | ✅ | 12 条成功轨迹 → 24 样本，LoRA（9.2M 参数，loss 0.366→0.158） |
| H-7.3 前后对比 | ✅ | 同 50 任务 pass@1 20%→50%（+30pp，95%CI 18–44pp，p<0.001，15 胜 0 负） |
| H-7.4 DPO/GRPO | ❌ 未做 | 同任务没有成功/失败配对（DPO=0 对）；GRPO 未开始，报告如实标注 |
