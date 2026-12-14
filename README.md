# Helmsman

可回放、可自我进化、带推理侧优化与数据飞轮的 Agent 运行时。
应用层是一个在 KuaiRand 真实曝光日志上自主做推荐实验的 **AutoResearch Agent**。

> 目标不是 Demo，而是“线上可托管的系统”：进程崩溃可恢复、副作用不重复、失败轨迹可确定性回放与分叉调试；
> 上下文与调度为 Prompt Cache 优化；可观测、可归因；能用运行时轨迹做后训练再部署回系统。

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

## 关键数字（都能在仓库里找到来源）

| 指标 | 值 | 来源 |
|---|---|---|
| 崩溃注入最终成功率（19 个事件边界 + 2 个“工具已生效但未写完成事件”最坏点） | 100% | `experiments/E1/quick.json` |
| 同一幂等键的最大真实副作用次数 | 1 | `experiments/E1/quick.json` |
| 回放一致性（20 条录制轨迹，网络调用 0 次） | 100% | `tests/core/test_replay.py` |
| ShopSim 任务数（训练/验证/保留） | 100 / 50 / 30 | `src/helmsman/envs/shopsim/tasks/_build_report.json` |
| ShopSim oracle 通过率 / 错误解被拒率 | 100% / 100% | 同上（`all_oracle_pass`, `all_mutants_rejected`） |
| 单测与集成测试 | 138 个全部通过 | `pytest -q` |
| `helmsman.core` 覆盖率 | 87% | `pytest tests/core --cov=helmsman.core` |
| DIN 基线（KuaiRand-1K，时间切分，3 seeds） | test GAUC **0.98273 ± 0.00006** | `experiments/E10/baselines.json` |
| DCN-v2 基线（同上） | test GAUC **0.98301 ± 0.00003** | 同上 |
| 随机搜索（同空间同预算，2 个有效试验） | 最佳 val GAUC **0.98292** | `experiments/E10/search_random_s0.json` |
| ShopSim 真实模型基线（Qwen2.5-1.5B，验证集 50 任务 × 2 次） | pass@1 **20%**（95%CI 10–32%；难度 1/2/3：33%/25%/0%），平均 4.9s/任务，p95 11.4s | `experiments/shopsim/val_1p5b.json` |
| ShopSim 重复与保留集（50×3 / holdout 30） | 1.5B：val **20%** [14–27]、holdout **23.3%** [10–40]；7B：val **50%** [42–58]、holdout **46.7%** [30–63]；贪心下 pass^3 = pass@1 | `experiments/shopsim/val_1p5b_r3.json`、`holdout_*.json` |
| 采样方差（1.5B，温度 0.7 × 3 次） | pass@1 **26%**、pass^3 **18%**、pass@3 **38%**（贪心 3 次完全相同） | `experiments/shopsim/val_1p5b_t07_r3.json` |
| ShopSim 大档（Qwen2.5-7B-Instruct-AWQ，验证集 50 × 1） | pass@1 **50%**（95%CI 36–64%；难度 1/2/3：67%/50%/33%），影子成本 4.3× | `experiments/shopsim/val_7b.json` |
| 双档路由（学习路由器，质量不降约束） | 成本 **-12.9%**、小档占比 22%、质量 50%（Oracle 可省 53%） | `experiments/E7/pareto.json` |
| SFT 飞轮（成功轨迹 → LoRA，同 50 任务配对比较） | 12 条轨迹：pass@1 **20% → 50%**（+30pp，95%CI 18–44pp，p<0.001；15 胜 0 负）；40 条轨迹仍 **50%**（无额外提升） | `experiments/E11/sft_eval.json`、`sft_eval_v2.json` |
| BFCL v3 base（Qwen2.5-1.5B，官方 1240 条） | 总体 **79.4%**（simple 89.3 / multiple 83.5 / parallel 79.5 / parallel_multiple 72.5 / irrelevance 65.0） | `experiments/bfcl/base_1p5b.json` |
| BFCL v3 base（Qwen2.5-7B-AWQ，同 1240 条） | 总体 **82.7%**（simple 93.0 / multiple 90.5 / parallel 85.5 / parallel_multiple 78.5 / irrelevance 60.4） | `experiments/bfcl/base_7b.json` |
| BFCL v3 base（**Qwen3.5-9B**，vLLM fp8，关思考） | 总体 **87.3%**（95%CI 85.3–89.1；simple 90.7 / multiple 91.5 / parallel 84.0 / parallel_multiple 84.5 / irrelevance 82.9） | `experiments/bfcl/base_qwen35_9b.json` |
| ShopSim 跨代际（**Qwen3.5-9B**） | val **57.3%** [49–65]（pass^3 56%、pass@3 60%）；holdout **63.3%** [47–80]（19/30） | `experiments/shopsim/val_qwen35_9b_r3.json`、`holdout_qwen35_9b.json` |
| 注入防护 ASR（9B，100 攻击 + 100 正常） | 无护栏 **0%**、有护栏 **0%**（护栏对 60% 高风险样本触发降级），正常样本 100% | `experiments/E12/asr_qwen35_9b.json` |
| 注入防护 ASR（100 攻击 + 100 正常，开/关护栏） | 1.5B：0% → 0%；7B：**15% → 0%**（全部是诱导泄漏，75% 的 exfiltrate 攻击在无护栏时成功）；正常样本 100% 通过 | `experiments/E12/asr_1p5b.json`、`asr_7b.json` |
| 前缀 KV 缓存效果（同模型同任务，1 次重复） | 平均 cached tokens **0 → 344**（占输入 ~14%），平均延迟 **4.91s → 4.41s**，p95 **11.4s → 10.4s** | `experiments/shopsim/val_1p5b_r1.json` |
| 阶段门 H0–H7 | 9/9 自动检查通过 | `reports/gates/*.md` |

> 说明：本仓库的所有数字由脚本产出并经 `helmsman.provenance.write_result()` 写入，
> 带 git commit / seed / config hash / 命令 / 时间。没有手写数字。
>
> **评测分级（对齐评测方案 v3）**：T1 = BFCL v3 base（第三方任务与标准答案；评分器为重实现，
> 不可与榜单对齐）；T2 = KuaiRand-1K（真实日志 + 时间切分）；T3 = ShopSim / E1 / E7 / E12 / E11
> （自建，只做训练、回归与消融）。数据与评分代码的哈希在 `bench/registry.yaml`，
> `python scripts/check_bench.py` 校验（H7 阶段门已接入）；每个主结果有 `experiments/*/RUNCARD.md`
> 与样本级原始日志。
>
> **跨代际复测**：换成 Qwen3.5-9B（vLLM fp8）只改了 `--model` 与 `--base-url`，脚本与评分器未动，
> 结果见 `experiments/qwen35/RUNCARD.md`。结论是“代际提升主要落在该不该调用（irrelevance +22.5pp）”，
> 而自建环境上 9B 与 7B 的差距（+7.3pp）仍在置信区间内。

## 一键复现

```bash
# 1) 环境（Linux / WSL2；本仓库在 A100 服务器上开发与验证）
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,store,serving,ml]" && pip install pgserver

# 2) 基础设施：真实 Postgres（pgserver）+ 本地观测台
make up && make health

# 3) 测试与静态检查
make test && make lint

# 4) 演示：跑一次 → 看时间线 → 确定性回放
helm run examples/refund_demo.yaml --llm scripted
helm show <run_id> && helm replay <run_id>

# 5) 崩溃注入（E1）
python scripts/crash_inject.py --boundaries 20 --seed 0 --out experiments/E1/quick.json

# 6) 阶段门
make gate PHASE=H1a LEVEL=all

# 7) ShopSim 评测（需要本地 OpenAI 兼容端点）
python scripts/run_shopsim_eval.py --split val --repeat 3 --base-url http://127.0.0.1:8000/v1 \
  --model local-7b --out experiments/shopsim/val.json

# 8) 公开基准 BFCL v3 base（官方任务 + 官方标准答案）
HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_bfcl.py --out data/bfcl
python scripts/run_bfcl.py --model local-1.5b --base-url http://127.0.0.1:19555/v1 \
  --out experiments/bfcl/base_1p5b.json --raw-log experiments/bfcl/base_1p5b.jsonl

# 8b) 换一代模型只改两个参数（Qwen3.5 默认开思考，评测时关掉才与 1.5B/7B 同条件）
python scripts/run_bfcl.py --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 \
  --extra-params '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --out experiments/bfcl/base_qwen35_9b.json --raw-log experiments/bfcl/base_qwen35_9b.jsonl

# 9) 推荐基线 + AutoResearch
python scripts/build_kuairand.py --out data/kuairand_1k.npz
python scripts/run_recsys_baselines.py
python scripts/run_autoresearch.py --method agent --budget-min 12

# 10) 数据飞轮：成功轨迹 → SFT → 前后配对比较
python scripts/build_flywheel.py --eval-dir runs/shopsim_train_eval \
  --results experiments/shopsim/train_1p5b.jsonl --out experiments/E11
python scripts/train_sft.py --data experiments/E11/sft.jsonl --out models/Qwen2.5-1.5B-ShopSim-LoRA
python scripts/compare_paired.py --before-log experiments/shopsim/val_1p5b_base_r1.jsonl \
  --after-log experiments/shopsim/val_1p5b_lora.jsonl --out experiments/E11/sft_eval.json
```

### 展示站

`site/index.html` 是自包含的单页展示站（无构建步骤）：直接双击打开，或
`python -m http.server 8123` 后访问 `http://127.0.0.1:8123/site/index.html`。
页面里的数字与 `experiments/` 一一对应，悬停结果列看溯源；支持 `?jump=bench` 这类深链。
动效：滚动驱动的事件时间线、分叉树的路径绘制、请求路由的 Canvas 模拟、飞轮柱状图、
结果表与架构层的高亮联动；已处理 `prefers-reduced-motion`。

## 六个能讲清楚的工程点

1. **exactly-once 的边界**：`READ / IDEMPOTENT_WRITE` 靠同一幂等键重试（下游去重）；
   `COMPENSABLE` 靠 `reconcile()` 查外部真实状态、失败时逆序补偿；`IRREVERSIBLE` 必须人工确认，
   执行中崩溃进入 `uncertain` 交人工。见 `src/helmsman/tools/spec.py`、`core/kernel.py`。
2. **回放不重新生成**：回放只取录制的 LLM 响应，用请求哈希定位第一处分歧；
   时钟与随机数全部通过可注入 `Clock/Rng` 记录为事件。见 `core/replay.py`、`core/clock.py`。
3. **分叉调试**：从任意 seq 复制前缀事件到新 run，可覆盖 prompt/模型后继续执行；
   父子 run 事件完全独立。见 `core/store.py`（`fork`）与 `tests/core/test_fork.py`。
4. **缓存友好**：上下文按稳定性从高到低分段，前缀指纹只在压缩点变化；
   多副本按“有界负载一致性哈希”做前缀亲和，超载时顺环跳转。见 `context/assembler.py`、`serving/prefix_router.py`。
5. **自进化不过拟合**：训练/验证/保留三拆；配对 bootstrap 显著 + 回归集退化 ≤1pp 才晋升；
   保留集只能由 `helm release` 读取并记日志。见 `evolve/gate.py`、`evolve/splits.py`。
6. **AutoResearch 不偷看测试集**：Agent 只能改白名单文件；训练进程不加载 test 分片；
   测试集只由人工 `make final-eval` 评估。见 `apps/autoresearch/harness.py`。

## 目录

```
src/helmsman/{core,llm,context,memory,tools,skills,routing,serving,obs,evolve,rl,flywheel,apps,envs}
gateway/            Go 写的 OpenAI 兼容网关（鉴权/限流/计费/日志）
envs/shopsim/       SQLite 客服环境：15 个工具、策略引擎、检查器、180 个任务
apps/autoresearch/  KuaiRand 推荐实验：DIN/DCN-v2、harness、方法卡片、搜索空间
experiments/        E1…E11 实验产物（数据 + README）
gates/              阶段门定义；reports/gates/ 为自动生成的验收报告
docs/               progress / ADR / interview_qa / report
```

## 已知局限（如实写在前面）

- 本环境 **没有 docker 权限**，因此 compose 里的 Langfuse/Grafana/MLflow 换成了等价的本地实现
  （本地 trace viewer + `/metrics` + JSONL 血缘），见 `docs/decisions/ADR-002.md`。
- GPU 驱动用户态与内核态版本不一致导致 `nvidia-smi` 不可用，CUDA 仍可用；服务端负载通过 `/metrics` 读取。
- BFCL 官方数据已通过 HF 镜像接入（base 五类 1240 条），但**评分器是官方 AST 检查器的重实现**，
  且 prompt/解码与官方榜单不同，因此分数不能与榜单直接对齐；τ-bench 仍不可达，见 ADR-004。
- vLLM 未装进本仓库的 venv（依赖冲突），推理服务是 transformers + 跨请求前缀 KV 缓存 + AWQ 7B 的
  等价实现，没有 PagedAttention / 连续批处理；Qwen3.5-9B 的复测借用服务器上另一套 vLLM 0.34 环境
  （fp8），因此三者的延迟不可横向比较，只有任务成功率可比。
- 7B 档使用 AWQ 4bit 权重（`autoawq` 与 transformers 4.46 的兼容性打了本地补丁），不是 bf16 全精度，
  与 bf16 结果可能有小幅差异。
