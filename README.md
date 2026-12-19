# Helmsman

**主线：Agent 运行时可靠性——如何记录、恢复、回放带副作用的 Agent 执行。**

Helmsman 把一次 Agent 运行当作一条**不可变事件流**：模型请求、工具调用、时钟与随机数抽样全部落盘，
`RunState` 永远由事件折叠得到。主线要回答三个问题：

1. 进程崩溃后，如何恢复到一致状态且**不重复副作用**；
2. 线上失败如何**确定性回放**、如何从任意一步**分叉**换策略重跑；
3. 这些语义在真实 Postgres、真实进程退出与**并发/故障负载**下是否仍然成立。

> 扩展与验证（非主线）：上下文前缀缓存与调度、双档路由、注入护栏、T1/T2/T3 分级评测、
> SFT 数据飞轮、KuaiRand AutoResearch。它们用来验证运行时在成本、安全与数据闭环上的延展性，
> 不抢主线叙事；细节见下文「扩展与验证」与 `docs/report.md`。

## 主线证据（先看这三条）

| 问题 | 实验/测试 | 结果 | 来源 |
|---|---|---|---|
| 崩溃恢复与幂等 | E1：19 个事件边界真实进程退出 + 2 个“工具已生效未完成”最坏点 | 恢复成功率 **100%**，同幂等键最大副作用 **1** 次，重复副作用 **0** | `experiments/E1/quick.json` |
| 确定性回放 | E2：20 条录制轨迹（1–4 轮工具调用） | 一致率 **100%**，网络调用 **0** 次，篡改第 k 步报分歧步 = k | `tests/core/test_replay.py` |
| 并发与故障下的存储语义 | E13：真实 Postgres 并发写入 + 同幂等键竞争 + fold 延迟 + LLM 端点故障 | 见 `experiments/E13/load.json` 与 `experiments/E13/RUNCARD.md` | `experiments/E13/` |

## 数字与边界（避免误读）

| 指标 | 是什么 | 不能说明什么 |
|---|---|---|
| E1 恢复 100% | 本机真实进程退出故障注入，19 边界 + 2 最坏点 | 不是多机分布式故障；不覆盖外部服务长时间不可用 |
| BFCL 79.4% / 82.7% / 87.3% | 官方 1240 条任务 + 自建 AST 重实现评分器，同链路对比 | **不能与公开榜单对齐**（prompt/解码/评分器均不同） |
| ShopSim 20% / 50% / 57.3% | 自建客服环境（T3），50 任务 × 3 次贪心 | 自建任务分布，不代表真实业务；9B vs 7B 差距 CI 重叠 |
| SFT 20% → 50% | 1.5B 单环境 LoRA，配对 bootstrap（+30pp，CI 18–44pp，p<0.001） | 40 条轨迹仍 50%（验证集饱和）；不能泛化成通用能力提升 |
| 双档路由 −12.9% | 同一验证集真实两档成败 + 影子价格 | 成本不是真实账单；质量上限 50% |
| 护栏 ASR 7B 15%→0% | 自建 100 攻击 + 100 正常 | 自建攻击集、单轮、单一注入通道；不能对标 AgentDojo |

## 架构

```
Apps:  ShopSim 客服 Agent（训练/自进化/RL 试验场）   AutoResearch Agent（KuaiRand）
                 │ Agent SDK                                    │
┌────────────────▼──────────────────────────────────────────────▼────────────┐
│ Helmsman Runtime (Python)                                                   │
│  M1 Kernel   事件溯源执行循环 · 断点恢复 · 确定性回放 · 分叉 · Saga · 人工确认      │
│  M2 Context  分段稳定性排布 · 4 种压缩 · 三层记忆 · 子 Agent 隔离 · 黑板 CAS       │
│  M3 Tools    ToolSpec 副作用四级 · MCP Client · Skills 索引与准出流水线            │
│  M4 Serving  难度路由 + 在线 LinTS · 有界负载一致性哈希前缀亲和调度 · Go 网关        │
│  M5 Obs      OTel GenAI span 树 · 成本对账 · 失败归因 · spotlighting + 注入检测     │
│  M6 Evolve   轨迹→归因→改写→配对 bootstrap 把关→灰度/回滚 · 保留集访问日志          │
└───────┬──────────────────────┬───────────────────────┬──────────────────────┘
        │ LLM Gateway(录制/回放)│ Event Store           │ Traces
   vLLM / OpenAI 兼容端点     Postgres(或 SQLite)      本地 trace viewer + /metrics
```

## 主线设计原理（事件溯源 · 副作用分级 · 回放/分叉）

### 1. exactly-once 是分级承诺，不是口号

Agent 调工具会改外部状态，崩溃后重试就可能重复退款。Helmsman 不声称“永不重复”，而是把副作用分四级：

| 级别 | 恢复策略 |
|---|---|
| `READ` / `IDEMPOTENT_WRITE` | 用同一幂等键重试，要求下游按幂等键去重 |
| `COMPENSABLE` | 先 `reconcile(idem_key)` 查外部真实状态：已生效就补写完成事件，未生效才重试；失败按逆序 `compensate` |
| `IRREVERSIBLE` | 执行前必须 `approval.granted`；执行中崩溃进入 `uncertain` 交人工，不猜、不重试 |

幂等键只依赖 `(run_id, step, call_index, name, 规范化 args)`，不含时间与随机数，所以任意崩溃点重算都一致
（`src/helmsman/core/events.py::make_idem_key`）。结论是：exactly-once 只对前两级成立，第三级只能做到
“至多一次 + 人工兜底”——这条边界写在代码注释和报告里。

### 2. 回放不重新生成，所以失败可以复现

模型有随机性，线上失败在本地复现不出来是 Agent 调试的最大痛点。Helmsman 的做法是：

- LLM 响应、时钟 tick、随机数抽样全部作为事件落盘，回放时按顺序消费录制值；
- 回放**不执行工具**，工具结果来自事件流，因此不会产生任何副作用；
- 请求哈希只用于“分歧检测”，第一处不一致就报出 seq 与 call_index，而不是悄悄重新生成。

`fork_run(at_seq=k)` 复制事件前缀到新 run，可覆盖 prompt 或模型后继续执行，父子 run 的事件完全独立——
这就是反事实调试。

## 扩展与验证（非主线）

> 以下能力用于验证主线运行时的延展性（成本、安全、评测、数据闭环），不作为项目第一叙事；
> 每项的数字边界见 `docs/report.md` 与下文「已知局限」。

### 3. 上下文按缓存命中设计

多轮 Agent 的上下文越滚越长，每轮重算前缀等于白烧钱。Helmsman 按**稳定性从高到低**分段
（system → 工具定义 → 历史 → 当前），前缀指纹只在压缩点变化；压缩有四种策略
（滑动窗口 / LLM 摘要 / 重要性保留 / 工具输出外置且可 `read_offload` 回读），
易变内容的位置由扫描测试盯住。

多副本场景下，纯哈希前缀亲和好但热点会压垮单卡，轮询均衡但缓存全废。Helmsman 用
**有界负载一致性哈希**：同一前缀稳定落到同一副本，超过负载上界 c（默认 1.25）时顺环跳转；
增删副本只迁移落在被增删虚拟节点区间的键（单测断言迁移比例 ≈1/n，误差 ±5%）。

### 4. 路由的目标函数是“质量不降的省钱”

双档路由（1.5B / 7B）用小档在**训练集**任务上的真实成败拟合难度特征
（文本哈希嵌入 + kNN 成功率 + 步数估计，逻辑回归 + sigmoid 校准），验证集只做阈值扫描，
约束写成“相对全走大档质量不下降”。在线侧用 LinTS（奖励 = success − λ·cost）纠正分布漂移。
关键不是省了多少，而是同时报告 oracle 上限，说明当前路由器离上限还有多远。

### 5. 工具返回的数据是不可信输入

订单备注、网页内容里可能藏着指令。Helmsman 的防线分两层：环境层强制业务策略
（生鲜不可退款、>500 元需先建工单、注销需 confirm），运行时层做护栏
（工具输出 spotlighting、中英双语规则检测、高风险工具集降级只读）。
护栏接在 Kernel 的执行路径上（`GuardedRegistry.get/has/openai_specs`），不是只存在于单测里。

### 6. 数据飞轮：把跑成功的那次变回能力

成功轨迹 → 去重（同任务保留最短成功）+ 去泄漏（任务 ID 与验证/保留集无交集）→ LoRA SFT
（只对 assistant turn 计 loss，工具定义与线上一致）→ **同一批验证任务配对比较**。
晋升门槛是配对 bootstrap 显著 + 回归集退化 ≤1pp；保留集只能由发布流程读取并留日志。

### 7. 评测当基础设施做

- **分级**：T1 公开基准（BFCL v3 base，第三方任务与标准答案）/ T2 公开数据 + 公开协议（KuaiRand 时间切分）/
  T3 自建环境（ShopSim、E1、E7、E12、E11，只做训练、回归与消融，不冒充外部效度）。
- **哈希锁定**：`bench/registry.yaml` 固定基准数据 commit、数据文件 sha256 与评分模块 sha256，
  `python scripts/check_bench.py` 校验并接入阶段门——改数据或改评分器会直接失败。
- **统计**：主结果 ≥3 次重复 + 95% 置信区间；微调前后用**配对** bootstrap；贪心重复完全相同时明确说明
  “CI 来自任务抽样而非采样方差”，并另用温度 0.7 单独测采样方差。
- **溯源**：所有结果 JSON 由 `helmsman.provenance.write_result()` 写入，带 git commit / seed /
  config hash / 命令；每个主结果配 run card 与样本级原始日志。
- **换模型不改评测代码**：新增一个模型只改 `--model` 与 `--base-url`（外加服务端特有参数），
  脚本、任务、检查器、评分器一行不动。

## 快速开始

环境：Linux / WSL2，Python 3.10+（本仓库在单卡 A100 上开发与验证）。

```bash
# 1) 环境
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,store,serving,ml]" && pip install pgserver

# 2) 基础设施：真实 Postgres（pgserver）+ 本地观测台
make up && make health

# 3) 测试与静态检查
make test && ruff check src tests scripts

# 4) 演示：跑一次 → 看时间线 → 确定性回放
helm run examples/refund_demo.yaml --llm scripted
helm show <run_id> && helm replay <run_id>
```

常用入口：

| 命令 | 作用 |
|---|---|
| `helm run / resume / replay / show / fork / approve` | 运行、恢复、回放、查看、分叉、人工确认 |
| `make gate PHASE=H7 LEVEL=all` | 阶段门（自动检查 + 生成报告） |
| `make obs` | 本地 trace viewer + `/dashboard` |
| `make go-build` / `make go-test` | Go 网关构建与单测（需要 Go 工具链，可用 `HELM_WS` 指定工作区） |
| `python scripts/check_bench.py` | 校验基准数据与评分器哈希 |

## 评测与复现

评测需要本地 OpenAI 兼容端点（仓库自带 `src/helmsman/serving/local_server.py`，
也可以直接指向 vLLM）。下面命令里的 `BASE` / `MODEL` 按你的服务填写。

```bash
BASE=http://127.0.0.1:19555/v1     # OpenAI 兼容端点
MODEL=local-1.5b                   # 端点上的模型名

# 公开基准 BFCL v3 base（官方任务 + 官方标准答案，1240 条）
HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_bfcl.py --out data/bfcl
python scripts/run_bfcl.py --model "$MODEL" --base-url "$BASE" \
  --out experiments/bfcl/base.json --raw-log experiments/bfcl/base.jsonl

# 自建环境 ShopSim：验证集 50 任务 × 3 次、保留集 30 任务 × 1 次
python scripts/run_shopsim_eval.py --split val --limit 50 --repeat 3 --seed 0 \
  --model "$MODEL" --base-url "$BASE" \
  --out experiments/shopsim/val.json

# 提示注入 ASR：100 攻击 + 100 正常，护栏开/关各一遍
python scripts/run_injection_eval.py --n-attack 100 --n-normal 100 \
  --model "$MODEL" --base-url "$BASE" \
  --out experiments/E12/asr.json

# 换一个模型（Qwen3.5 默认开思考，评测时关掉才与单轮直出的模型同条件）
python scripts/run_bfcl.py --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 \
  --extra-params '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --out experiments/bfcl/base_qwen35_9b.json

# 推荐基线 + AutoResearch
python scripts/build_kuairand.py --out data/kuairand_1k.npz
python scripts/run_recsys_baselines.py
python scripts/run_autoresearch.py --method agent --budget-min 12

# 数据飞轮：成功轨迹 → SFT → 前后配对比较
python scripts/build_flywheel.py --eval-dir runs/shopsim_train_eval \
  --results experiments/shopsim/train_1p5b.jsonl --out experiments/E11
python scripts/train_sft.py --data experiments/E11/sft.jsonl --out models/Qwen2.5-1.5B-ShopSim-LoRA
python scripts/compare_paired.py --before-log experiments/shopsim/val_1p5b_base_r1.jsonl \
  --after-log experiments/shopsim/val_1p5b_lora.jsonl --out experiments/E11/sft_eval.json
```

## 关键结果

所有数字由脚本产出并经 `write_result()` 写入 `experiments/`，可在同名文件中核对。

| 指标 | 值 | 来源 |
|---|---|---|
| 崩溃注入恢复（19 个事件边界 + 2 个“工具已生效但未写完成事件”最坏点） | 成功率 100%，重复副作用 0，同一幂等键最大副作用 1 次 | `experiments/E1/quick.json` |
| 回放一致性（20 条录制轨迹） | 100%，网络调用 0 次 | `tests/core/test_replay.py` |
| 并发与故障负载（E13） | 16 个 run 并发 320 事件全部落库且 seq 连续（3,217 events/s）；同 run / 同幂等键 8 写者恰好 1 成功、7 个 `ConcurrencyError`；fold 5000 事件 p50 26.8ms；热点路由峰值 1.71× → 1.05×；LLM 5xx 重试成功、4xx 不重试 | `experiments/E13/load.json`、`experiments/E13/RUNCARD.md` |
| ShopSim 任务与质量 | 180 任务（100/50/30）；oracle 100% 通过、错误解 100% 被拒、随机 Agent <5% | `src/helmsman/envs/shopsim/tasks/_build_report.json` |
| 前缀 KV 缓存（同模型同任务） | 平均 cached tokens 0 → 344（约 14% 输入），平均延迟 4.91s → 4.41s，p95 11.4s → 10.4s | `experiments/shopsim/val_1p5b.json`、`val_1p5b_r1.json` |
| ShopSim 验证集（50 × 3，贪心） | 1.5B 20% [14–27]；7B-AWQ 50% [42–58]；Qwen3.5-9B 57.3% [49–65] | `experiments/shopsim/val_*_r3.json` |
| ShopSim 保留集（30 × 1，只在发布时读） | 1.5B 23.3% [10–40]；7B 46.7% [30–63]；9B 63.3% [47–80] | `experiments/shopsim/holdout_*.json` |
| 采样方差（1.5B，温度 0.7 × 3） | pass@1 26%、pass^3 18%、pass@3 38% | `experiments/shopsim/val_1p5b_t07_r3.json` |
| BFCL v3 base（1240 条官方任务） | 1.5B 79.4%；7B-AWQ 82.7%；Qwen3.5-9B 87.3%（95%CI 85.3–89.1） | `experiments/bfcl/base_*.json` |
| 双档路由（质量不降约束） | 成本 −12.9%、小档占比 22%、质量保持 50%（oracle 可省 53%） | `experiments/E7/pareto.json` |
| 注入防护 ASR（100 攻击 + 100 正常） | 7B：15% → 0%（全部为 canary 泄漏）；1.5B 与 9B：0%；正常样本 100% 通过 | `experiments/E12/asr_*.json` |
| 数据飞轮 SFT（同一验证集配对） | 12 条成功轨迹：20% → 50%（+30pp，95%CI 18–44pp，p<0.001，15 胜 0 负）；40 条仍 50% | `experiments/E11/sft_eval.json`、`sft_eval_v2.json` |
| 推荐基线（KuaiRand-1K，时间切分，3 seeds） | DIN test GAUC 0.98273 ± 0.00006；DCN-v2 0.98301 ± 0.00003 | `experiments/E10/baselines.json` |
| 测试与阶段门 | 138 个测试通过；ruff 干净；`make gate PHASE=H7 LEVEL=all` 通过（含 H0–H6 的 L1 硬门槛回归） | `pytest -q`、`scripts/gate.py` |

三点值得注意的结论：

1. **更强的模型更会调用，也更不肯拒绝**：7B 在 BFCL 四个“该调用”的类别上全面更高，但 `irrelevance`
   反而更低（60.4% vs 65.0%）；换到 Qwen3.5-9B 后总分 +4.6pp，主要来自 `irrelevance`（60.4% → 82.9%）。
   过度调用要靠运行时层兜（只读降级、确认、澄清），不是换大模型能解决的。
2. **自建环境的瓶颈不在模型大小**：9B 比 7B 只高 7.3pp 且置信区间重叠，两者能解的任务类别几乎互补。
3. **扩数据没有额外提升**：成功轨迹从 12 条扩到 40 条，验证集仍停在 50%——这是验证集对 1.5B 的可解上限。

## 目录结构

```
src/helmsman/{core,llm,context,memory,tools,skills,routing,serving,obs,evolve,rl,flywheel,apps,envs}
gateway/            Go 写的 OpenAI 兼容网关（鉴权/限流/计费/日志）
envs/shopsim/       SQLite 客服环境：15 个工具、策略引擎、检查器、180 个任务
apps/autoresearch/  KuaiRand 推荐实验：DIN/DCN-v2、harness、方法卡片、搜索空间
experiments/        实验产物（结果 JSON + run card；原始样本日志不进 git）
gates/              阶段门定义；reports/gates/ 为自动生成的验收报告
bench/registry.yaml 基准数据与评分器的哈希清单
scripts/            评测、阶段门、数据构建与训练脚本
site/index.html     自包含的单页说明站（无构建步骤，可离线打开）
docs/               report（实验报告）/ progress（进度）/ decisions（ADR）
```

## 已知局限

- **外部效度**：ShopSim 是自建环境，任务分布由我们决定。BFCL 补上了工具调用的外部证据，
  但评分器是官方 AST 检查器的**重实现**，prompt 与解码也与官方榜单不同，因此分数不能与榜单对齐。
- **基准覆盖**：τ²-bench、SWE-bench、AppWorld、AgentDojo、Terminal-Bench 尚未接入
  （官方仓库不可达或超出本机预算）；E12 的攻击样本是自建的，不能与 AgentDojo 对齐。
- **推理栈**：本仓库自带的推理服务是 transformers + 跨请求前缀 KV 缓存 + AWQ 7B 的等价实现，
  没有 PagedAttention / 连续批处理 / 投机解码；Qwen3.5-9B 的复测借用外部 vLLM 环境（fp8），
  因此不同模型之间的**延迟不可横向比较**，只有任务成功率可比。
- **量化**：7B 档使用 AWQ 4bit 权重（`autoawq` 与 transformers 4.46 的兼容性打了本地补丁），与 bf16 可能有小幅差异。
- **后训练**：DPO 只配出 1 对偏好数据（同任务成败由类别决定），未训练；GRPO 未做。
- **环境**：无 docker 权限，Langfuse/Grafana/MLflow 换成等价的本地实现；`nvidia-smi` 因驱动版本不匹配不可用，
  GPU 负载从服务端 `/metrics` 读取。相关取舍见 `docs/decisions/`。
- **静态检查**：`ruff` 干净；`mypy` 仍有历史遗留报错（集中在 recsys 与 serving 的类型标注），未清理。
- **存储与并发**：SQLite 只适合单进程/单测/本地开发，跨进程并发必须用 Postgres；E13 验证了真实 Postgres
  的并发冲突、幂等竞争、fold 延迟与 LLM/DB 故障路径，但未做多机主从切换与长稳压测（见 `docs/deployment.md`）。

## 文档

- `docs/report.md`：实验报告，含评测分级、每个实验的设置与结果、失败与局限
- `docs/progress.md`：按阶段记录的任务卡与验证方式
- `docs/deployment.md`：单机最小部署拓扑、三种运行模式、存储与故障边界
- `docs/decisions/`：架构决策记录（ADR）
- `experiments/E13/RUNCARD.md`：负载/并发/故障验证（E13）的完整设置与结果
- `experiments/qwen35/RUNCARD.md`：跨代际复测的完整设置（模型、服务、命令、结果、可比性边界）
