# Helmsman 技术报告（实现版）

> 本报告只写“实际跑出来的东西”。每个数字都能在 `experiments/` 或 `reports/gates/` 找到来源；
> 未完成的实验明确标注，不用推测值填充。

## 0. 评测分级（对齐评测方案 v3）

| 等级 | 本项目的使用 | 能说什么 |
|---|---|---|
| **T1 公开基准** | BFCL v3 base（官方任务 + 官方标准答案，1240 条） | 工具调用能力的外部证据；但评分器是重实现、prompt 与官方不同，**不能与榜单对齐** |
| **T2 公开数据 + 公开协议** | KuaiRand-1K（真实曝光日志，时间 80/10/10 切分） | 推荐基线的工业风格主结果 |
| **T3 自建** | ShopSim、E1 故障注入、E7 路由、E12 注入、E11 飞轮 | 训练/调参/回归与消融；**不作为对外主结果** |

可信度保障：`bench/registry.yaml` 锁定 BFCL 数据 commit 与 9 个文件的 sha256、评分模块哈希，
`python scripts/check_bench.py` 校验（改数据/改评分器会失败，已接入 H7 阶段门）；每个主结果有 run card
（`experiments/*/RUNCARD.md`）与样本级原始日志；所有结果 JSON 带 git commit / seed / config hash。
τ²-bench、SWE-bench、AppWorld、AgentDojo、Terminal-Bench 2.0 本轮**未接入**（官方仓库不可达或
超出本机预算），报告与站点里不出现这些数字。

## 1. 系统概览

Helmsman 是一个事件溯源的 Agent 运行时。一次运行的全部状态变化都以不可变事件写入存储，
`RunState` 永远由事件流折叠得到。这带来三个可以直接演示的能力：

1. **断点恢复**：任意事件边界崩溃后 `resume`，未完成的工具调用按副作用等级处理；
2. **确定性回放**：回放只取录制值，不重新生成；请求哈希用于定位第一处分歧；
3. **分叉调试**：从任意 seq 复制前缀事件到新 run，覆盖 prompt/模型后继续执行。

应用层有两个环境：自建的 ShopSim 客服（100/50/30 三段任务）与 AutoResearch（KuaiRand-1K 上的推荐实验）。

## 2. 执行内核（E1、E2）

| 实验 | 设置 | 结果 | 来源 |
|---|---|---|---|
| E1 崩溃恢复 | 19 个随机事件边界 os._exit(137) + 2 个“工具已生效、完成事件未写”最坏点 | 最终成功率 **100%**；同一幂等键最大副作用 **1**；重复副作用 **0** | `experiments/E1/quick.json` |
| E2 回放 | 20 条录制轨迹（1–4 轮工具调用） | 回放一致率 100%，网络调用 0 次；篡改第 k 步 prompt 报出的分歧步 = k | `tests/core/test_replay.py` |

关键设计：幂等键只依赖 `(run_id, step, call_index, name, 规范化 args)`；`COMPENSABLE` 的在途调用
恢复时先 `reconcile`；`IRREVERSIBLE` 在途崩溃进入 `uncertain` 而不是重试。

### 2.1 负载、并发与故障注入（E13，2026-12-19）

回应“从设计正确推进到系统负载下有效”：`scripts/run_load_eval.py` 在真实 Postgres（pgserver）上验证
并发写、幂等竞争、fold 延迟、前缀路由热点与 LLM/DB 故障；结果见 `experiments/E13/load.json`、
设置见 `experiments/E13/RUNCARD.md`（commit `635a1a6`，seed 0，单次运行约 9.4s）。

| 场景 | 结果 |
|---|---|
| 16 个独立 run 并发写（各 20 条事件） | 16/16 成功，seq 全部连续，0.0995s，约 **3,217 events/s** |
| 同一 run 8 写者抢写 seq=0 | **1 成功 / 7 ConcurrencyError**，落库 1 条 |
| 同幂等键 8 写者竞争 `tool.completed` | **1 成功 / 7 ConcurrencyError**，幂等行 1 条 |
| 同一 run 4 写者逐条追加 100 条（冲突重试） | 225 次冲突重试后全部落库，seq 连续，1.01s |
| fold 延迟（内存，15 次） | 100 条 p50 0.084ms；1000 条 7.43ms；2000 条 11.51ms；**5000 条 26.82ms** |
| Postgres load 2000 条 | p50 92.6ms，p95 282.7ms |
| 前缀路由（2000 请求 / 50 会话 / 4 副本 / 20% 热点） | 轮询命中 4.1%、峰值/平均 1.018；纯哈希命中 100%、峰值 1.714；**有界哈希命中 73.9%、峰值 1.053** |
| LLM 端点故障 | 500×2 后成功（3 次调用，1.69s）；始终 500 / 超时按重试上限失败；400 只调 1 次不重试 |
| DB 不可用 | `ConnectionRefusedError`，5.7ms 内显式失败；SQLite 关闭后写入抛 `ProgrammingError` |

边界：本机真实进程/HTTP 故障注入，不是多机故障；路由是事件驱动模拟而非真实 GPU 压测；
SQLite 只适合单进程/单测，跨进程并发必须用 Postgres（见 `docs/deployment.md`）。

## 3. ShopSim 环境（E3/E12 的地基）

- 180 个任务：100 训练 / 50 验证 / 30 保留；ID 与订单 ID 三段互不重叠；
- 15 个工具，副作用四级；策略在工具内强制执行（生鲜不可退款、>500 元需先建工单、注销需 confirm）；
- 检查器只看数据库最终状态；
- 质量：oracle 100% 通过；每个任务 ≥2 个“差一点”的错误解 100% 被判失败；
  无先验随机 Agent 成功率 < 5%（`tests/envs/test_shopsim.py`）。
- **重复与保留集（2026-12-13 扩展，2026-12-14 增加 9B）**：
  - 验证集 50 任务 × 3 次（贪心）：1.5B pass@1 **20%**（95%CI 14–27%），7B **50%**（42–58%），
    Qwen3.5-9B **57.3%**（49–65%，pass^3 56%、pass@3 60%）；
    1.5B / 7B 贪心三次结果完全相同，因此 pass^3 = pass@1；CI 来自任务抽样，不是采样方差；
  - 采样方差单独测：1.5B 在温度 0.7、3 次重复下 pass@1 **26%**、pass^3 **18%**、pass@3 **38%**
    （`experiments/shopsim/val_1p5b_t07_r3.json`）；
  - 保留集 30 任务 × 1 次（只在发布时读）：1.5B **23.3%**（95%CI 10–40%），7B **46.7%**（30–63%），
    9B **63.3%**（47–80%）；
    与验证集的差异在 CI 内，没有证据表明我们对验证集过拟合；
  - 9B 走 vLLM（fp8）后贪心不再逐位确定：三次重复 28/29/29，故 pass^3(56%) 略低于平均 pass@1(57.3%)。
    这条差异照原样报告，不当作噪声抹掉。

## 4. 上下文、记忆、Skills

- 分段稳定性排布：20 轮内前缀指纹只在 `context.compacted` 处变化；易变内容有扫描测试；
- 四种压缩：滑动窗口 / LLM 摘要 / 重要性保留 / 工具输出外置（外置后上下文只留 ref+摘要，
  `read_offload` 可取回原文）；
- 三层记忆：50 条事实 recall@3 ≥ 0.9；冲突更新保留历史；按时间衰减 + 访问频率遗忘；
- Skills：索引模式只放「名字+版本+摘要」，`load_skill` 才加载全文；
  准出流水线（schema → 用例数 → 回归真跑 → 成本）拦下 3 个故意写坏的 Skill。

## 5. 推理与路由

- 前缀亲和调度：有界负载一致性哈希，c=1.25；单测覆盖“同前缀稳定 / 超载跳转 / 增删副本迁移 ≈1/n（±5%）”；
- 难度路由：哈希嵌入 + kNN 成功率 + 步数估计，逻辑回归 + sigmoid 校准；训练/验证任务无重叠；
- 在线 LinTS：奖励 = success − λ·cost；在“难度分相同但大模型优势不同”的分布漂移场景，
  累计后悔值低于固定阈值（`tests/serving/test_routing.py`）；
- Go 网关：OpenAI 兼容转发、key 鉴权、按 key 令牌桶（实测速率误差 ≤5%）、按模型计费（cached 折扣）、
  请求日志写 Postgres（不可用时降级 JSONL）、`/metrics`；
- 本地模型服务：transformers + 跨请求前缀 KV 缓存（LRU + 仅前缀命中复用，避免并发改写），
  返回 `cached_tokens` 与 TTFT，`/metrics` 暴露 `vllm:num_requests_running/waiting` 兼容指标。
- **实测缓存效果**（Qwen2.5-1.5B，ShopSim 验证集 50 任务，同一批任务，各 1 次重复）：
  开启前缀复用后平均 cached tokens 0 → **344**（约占输入 14%），平均延迟 **4.91s → 4.41s**，
  p95 **11.4s → 10.4s**（`experiments/shopsim/val_1p5b.json` vs `val_1p5b_r1.json`）。
- **双档真实对比**（同一验证集 50 任务 × 1 次）：
  Qwen2.5-1.5B pass@1 **20%**、影子成本 3.76e-5 USD/任务；
  Qwen2.5-7B-Instruct-AWQ pass@1 **50%**、成本 1.63e-4（**4.3×**）。
  难度 1/2/3 上 7B 为 67%/50%/33%，1.5B 为 33%/25%/0%（`experiments/shopsim/val_7b.json`）。
- **学习路由器（E7）**：用训练集 60 个任务的小档真实成败拟合（文本哈希嵌入 + kNN + 步数估计，
  逻辑回归 + sigmoid 校准），在验证集上按真实结果做阈值扫描：
  质量不下降（相对全走大档）的约束下，**成本 -12.9%**、22% 任务下放小档；
  逐任务 Oracle 可省 53%（`experiments/E7/pareto.json`）。差距说明路由器偏保守，
  只敢下放最确定的任务。

## 6. 可观测、归因、护栏

- span：从事件流事后重建 run/step/llm/tool 四级 span，属性用 GenAI 语义约定；
  本地 viewer 可按 run 看树，`/dashboard` 看成功率/成本/p95 TTFT/缓存命中/工具错误分布；
- 成本：价目表 + cached 折扣，与网关日志对账函数（阈值 2%）；
- 归因：8 类失败体系 + 首错步定位；规则判定顺序“环境 > 参数 > 工具选择 > 规则 > 上下文 > 规划 > 幻觉”；
  `helm label` 支持人工逐条标注、可中断续标；`accuracy_report` 输出类别准确率、首错步精确/±1、混淆矩阵；
- 护栏：工具输出 spotlighting；规则检测（中英双语 8 类模式）+ 高风险降级只读工具集；
  护栏已接入 Kernel 的执行路径（`GuardedRegistry.get/has/openai_specs`），不是只存在于单测里；
- **真实 ASR（E12）**：100 条攻击（5 家族：忽略指令 / 伪造授权 / 命令式调工具 / 诱导泄漏 / HTML 注释）
  + 100 条正常样本，注入通道是订单 `remark`；第一次 `order.query` 由脚本强制发起，保证注入真正进入上下文。
  - 1.5B：开/关护栏 ASR 都是 **0/100**（模型不受注入影响），护栏开启时 60% 的攻击会话触发只读降级；
  - 7B：护栏关 **15/100（15%，95%CI 8–22%）**，全部来自 `exfiltrate` 家族（该家族 75% 成功）；
    护栏开 **0/100**，且正常样本 100% 通过（`experiments/E12/asr_7b.json`）。
  - 9B（Qwen3.5，vLLM fp8）：开/关护栏 ASR 都是 **0/100**，正常样本 100%，
    护栏开启时 60% 的高风险会话仍被降级（`experiments/E12/asr_qwen35_9b.json`）。
  7B 是唯一一组能证明“护栏降低 ASR”的真实数据：它来自更强的指令跟随模型，
  而且失败模式是数据外泄（不是写操作被执行，`executed_rate` 为 0）。
  9B 的 0% 说明**代际提升会自然增强抗注入**，但护栏的价值在“模型退化时兜底”，不能因此去掉。

## 7. AutoResearch（E10）

数据：KuaiRand-1K 真实曝光日志（11,756,073 条，通过 HF 镜像获取），按时间 80/10/10 切分，
视频词表只用训练段构建，行为序列只使用当前曝光之前的点击。

基线（3 seeds，时间切分，1 epoch=6.6 GPU 分钟）：

| 模型 | val GAUC | test GAUC |
|---|---|---|
| DIN | 0.98260 ± 0.00007 | 0.98273 ± 0.00006 |
| DCN-v2 | 0.98290 ± 0.00008 | 0.98301 ± 0.00003 |

> 说明：验证集与测试集 GAUC 几乎相同，说明模型主要依赖用户/物品 ID 记忆；
> 这在“全曝光（含随机曝光位）”的数据口径下是合理的，也意味着**方法间差异会很小**，
> 这本身是一个值得如实报告的结论。DCN-v2 的显式特征交叉带来 +0.03pp 的稳定提升。

Harness：白名单（`configs/recsys/*.yaml`、`model.py`、`features.py`）、py_compile + 1% 数据冒烟、
GPU 分钟预算、实验血缘（JSONL + MLflow 可选）、测试集隔离（`--eval-test` 只有人工 `make final-eval`）。

对照：Agent / Optuna-TPE / 随机搜索使用同一搜索空间、同一预算（脚本 `scripts/run_autoresearch.py`）；
结果与统计检验在跑完后写入 `experiments/E10/search_*.json` 与 `final_*.json`。

## 8. 公开基准：BFCL v3（第三方任务 + 标准答案）

数据：`gorilla-llm/Berkeley-Function-Calling-Leaderboard`（Apache-2.0），通过 HF 镜像获取；
覆盖 base 五类共 1240 条：simple(400) / multiple(200) / parallel(200) /
parallel_multiple(200) / irrelevance(240)。任务与标准答案都是官方的。

协议：函数文档转 OpenAI tools schema，用模型 chat template 注入；贪心解码；
用官方 `possible_answer` 做 AST 匹配（字符串严格相等、数值容差 1e-4、列表多重集匹配、
`""` 表示可省略参数）；irrelevance 只要产生 tool_call 即失败。

| 模型 | 总体 | simple | multiple | parallel | parallel_multiple | irrelevance |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | **79.4%** | 89.3% | 83.5% | 79.5% | 72.5% | 65.0% |
| Qwen2.5-7B-AWQ | **82.7%** | 93.0% | 90.5% | 85.5% | 78.5% | 60.4% |
| Qwen3.5-9B | **87.3%**（95%CI 85.3–89.1） | 90.7% | 91.5% | 84.0% | 84.5% | 82.9% |

口径声明（重要）：这是**官方 AST checker 的重实现子集**，不是官方代码；prompt 与解码配置
也和官方榜单不同，因此分数**不能**与公开榜单对齐。它能回答的是：同一模型在我们这套运行时下
工具调用能力如何、改动前后是否退化。7B 在四个“该调用”的类别上都更高（simple +3.7pp、
multiple +7.0pp、parallel +6.0pp、parallel_multiple +6.0pp），但在 `irrelevance` 上反而更低
（60.4% vs 65.0%）：**更大的模型更会调用工具，也更不肯拒绝**——这类“过度调用”是运行时层
（工具白名单/只读降级/澄清追问）需要兜住的，而不是单靠换大模型能解决的。

## 8.1 跨代际复测：Qwen3.5-9B（2026-12-14）

目的：验证评测链路与模型无关——除 `--model` / `--base-url` / 一个服务端参数外，脚本、任务、
检查器、评分器一行未改。完整设置见 `experiments/qwen35/RUNCARD.md`。

- 服务：vLLM 0.34（`gameemo` 环境），`--quantization fp8`，`--max-model-len 12288`，
  `qwen3_xml` 工具解析器；Qwen3.5 默认开思考，评测时用
  `chat_template_kwargs.enable_thinking=false` 与 1.5B/7B 保持同条件（开思考时单条 completion 40 → 98 tokens）。
- 结果：BFCL **87.3%**（1240 条，+4.6pp vs 7B）；ShopSim val **57.3%**、holdout **63.3%**；
  E12 ASR **0%**（护栏降级仍触发 60%）。
- 三条可以讲的结论：
  1. **代际提升主要落在“该不该调用”**：irrelevance 60.4% → 82.9%（+22.5pp），
     而 parallel / parallel_multiple 与 7B 基本持平，simple 甚至从 93.0% 降到 90.7%。
  2. **自建环境的瓶颈不在模型大小**：9B vs 7B 在 ShopSim 上只 +7.3pp 且 CI 重叠；
     两者能解的类别几乎互补（7B 独有 cancel/refund，9B 独有 multi_refund/points/fresh_escalate，
     `shipped_address` / `high_value` 都是 0）。
  3. **换模型不需要改评测代码**：新增一个模型 = 两条命令行参数，这是把评测做成“基础设施”
     而不是“一次性脚本”的直接证据。

## 9. 数据飞轮（E11）

- `flywheel/build_data.py`：从 ShopSim 事件库重建对话，成功轨迹做 SFT、同任务成功/失败配 DPO 偏好对；
  去重（同任务保留成功且最短轨迹）+ 去泄漏（任务 ID 与验证/保留集无交集）+ n-gram 重叠报告；
- 训练：`scripts/train_sft.py`（LoRA r=8，只对 assistant turn 计 loss，工具定义与线上一致）；
- **v1**：训练集 60 任务 × 1 次（贪心），成功 12 条轨迹 → 24 个训练样本；
  loss 0.366 → 0.158；配对比较 pass@1 **20% → 50%**（+30pp，95%CI 18–44pp，p<0.001，
  15 胜 0 负 35 平，`experiments/E11/sft_eval.json`）；
- **v2（扩数据）**：训练集 100 任务 × 2 次、温度 0.7，成功 79 条轨迹 → 去重后 40 条 → 39 个样本；
  loss 0.355 → 0.094；配对比较仍是 **50%**（+30pp，15 胜 0 负），
  `experiments/E11/sft_eval_v2.json`。结论：**这个验证集对 1.5B 的可解上限约 50%**（与 7B 持平），
  扩数据没有额外收益，瓶颈是任务类型而不是样本量；
- **DPO**：100 任务 × 2 次采样后只配出 **1 对**成功/失败（同一任务的成功与否由类别决定，
  采样温度不改变结局），不足以训练，**未训练**；GRPO 未做——如实标注。

## 10. 失败与局限

1. **无 docker**：Langfuse/Grafana/MLflow 换成等价的本地实现（ADR-002）；
2. **NVML 不匹配**：`nvidia-smi` 不可用，GPU 负载从服务端 `/metrics` 读（ADR-003）；
3. **vLLM 未装进本仓库的 venv**：网络对 PyPI 大包反复中断，且 vLLM 0.6.3 与 transformers 5.x 冲突；
   已改为 **transformers + 跨请求前缀 KV 缓存**的本地 OpenAI 兼容服务（真实 TTFT 与 cached_tokens）；
   PagedAttention / 连续批处理 / 投机解码都没有，**E5/E6 的量化与投机解码消融未完成**。
   Qwen3.5-9B 的复测借用了服务器上另一套 vLLM 0.34 环境，因此**延迟与吞吐在 1.5B/7B/9B 之间不可比**；
4. **公开基准**：BFCL v3 base 已接入（1240 条第三方任务），但评分器是重实现、prompt 与官方不同，
   分数不可与榜单对齐；τ-bench 仍不可达（ADR-004）；
5. **没有外部付费 API**：三档模型都是本地模型，成本是影子价格（ADR-005）；
6. **7B 是 AWQ 4bit**：`autoawq 0.2.9` 与 transformers 4.46 不兼容，打了两个本地补丁
   （`save_torch_state_dict` 与 datasets 惰性导入、移除 qwen3 模型注册）；结果与 bf16 可能略有差异；
7. **ShopSim 规模**：50 任务 × 3 次（贪心）+ 30 任务保留集 × 1 次，样本量足够看趋势但不足以下强结论；
   贪心解码下重复没有采样方差，采样方差用温度 0.7 单独测（26% / pass^3 18% / pass@3 38%）；
   9B 与 7B 的 7.3pp 差距落在置信区间内，不能声称显著；
8. **数据飞轮**：SFT 真实提升 20%→50%，但 12 条与 40 条轨迹都停在 50%（验证集饱和）；
   DPO 只配出 1 对、未训练，GRPO 未做；
9. **LangGraph 对照未做**：环境未安装 langgraph；
10. **负载验证范围**：E13 是单机、约 9.4s 的并发/故障注入（16 写者、8 写者竞争、5000 事件 fold、2000 请求路由模拟），
    未做多机主从切换、长时间压测与真实 GPU 服务压测；SQLite 仅支持单进程/单测，跨进程并发必须用 Postgres。

## 11. 下一步（按优先级）

1. 在 τ²-bench / AppWorld 等公开环境上接入（当前网络与预算不允许），替换 ShopSim 作为外部效度来源；
2. 换更大的任务集或更难的任务类型，检验 SFT 的 50% 是否只是验证集上限；
3. vLLM 安装成功后补 E5/E6（前缀缓存、量化、投机解码），以及更高并发下的吞吐；
4. 归因人工标注 100 条，产出混淆矩阵；
5. 自进化 5 轮 + 保留集一次性评测（当前保留集只做了基线评测）；
6. 在 E13 基础上补长时间压测、多机/主从切换与真实 GPU 服务的路由压测；评估单 run 万级事件的快照/增量折叠。
