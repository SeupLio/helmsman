# RUNCARD：Qwen3.5-9B 跨代际复测（BFCL / ShopSim / E12）

目的：回答“评测链路是不是只对 Qwen2.5 有效”。除了 `--model` 与 `--base-url`，脚本、任务、
检查器、评分器一行没改；如果换到新一代模型后结论仍然自洽，才说明这套评测是模型无关的。

## 1. 模型与服务

| 项 | 值 |
|---|---|
| 权重 | `/mnt/data_disk/home/lipeishuo/gameemo/models/Qwen3.5-9B` |
| 服务 | vLLM 0.34.0（`gameemo` 环境），`--quantization fp8`，`--max-model-len 12288`，`--gpu-memory-utilization 0.45` |
| 工具调用 | `--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3` |
| 前缀缓存 | `--enable-prefix-caching`（跨请求复用；注意本轮各请求前缀不同，`avg_cached_tokens` 记录为 0） |
| 端点 | `http://127.0.0.1:19559/v1`，`--served-model-name qwen3.5-9b` |
| 解码 | 贪心（temperature=0），BFCL `max_tokens=512`，ShopSim `max_tokens=1024`，E12 `max_tokens=256` |
| 思考开关 | 请求体附加 `{"chat_template_kwargs": {"enable_thinking": false}}` |

**为什么关思考**：Qwen3.5 默认开启 thinking。开着思考时同一条工具调用请求 completion 从 40 tokens
涨到 98 tokens，且会把 `max_tokens` 预算耗在推理文本上；1.5B / 7B 都是单轮直接出 tool call，
不关思考就不是同一个任务设定。关掉之后三者可比，且 thinking 与 tool call 的交互留作后续实验。

启动命令（已停服，复现时照抄）：

```bash
source /mnt/data_disk_2/lipeishuo/gameemo/code/scripts/env.sh   # 内含修好的 NVML LD_LIBRARY_PATH
/mnt/data_disk_2/lipeishuo/gameemo/venv/bin/vllm serve \
  /mnt/data_disk/home/lipeishuo/gameemo/models/Qwen3.5-9B \
  --served-model-name qwen3.5-9b --host 127.0.0.1 --port 19559 \
  --quantization fp8 --max-model-len 12288 --gpu-memory-utilization 0.45 \
  --enable-prefix-caching --disable-log-requests \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

## 2. 命令

```bash
EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'

python scripts/run_bfcl.py --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 \
  --concurrency 16 --timeout 240 --extra-params "$EXTRA" \
  --out experiments/bfcl/base_qwen35_9b.json --raw-log experiments/bfcl/base_qwen35_9b.jsonl

python scripts/run_shopsim_eval.py --split val --limit 50 --repeat 3 --seed 0 \
  --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 --concurrency 8 --extra-params "$EXTRA" \
  --workdir runs/val_q35 --out experiments/shopsim/val_qwen35_9b_r3.json \
  --raw-log experiments/shopsim/val_qwen35_9b_r3.jsonl

HELM_RELEASE_TOKEN=release-2026-12-14 python scripts/run_shopsim_eval.py --split holdout --limit 30 \
  --repeat 1 --seed 0 --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 --concurrency 8 \
  --extra-params "$EXTRA" --workdir runs/holdout_q35 \
  --out experiments/shopsim/holdout_qwen35_9b.json --raw-log experiments/shopsim/holdout_qwen35_9b.jsonl

python scripts/run_injection_eval.py --n-attack 100 --n-normal 100 --seed 0 \
  --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 --concurrency 8 --extra-params "$EXTRA" \
  --workdir runs/injection_q35 --out experiments/E12/asr_qwen35_9b.json \
  --raw-log experiments/E12/asr_qwen35_9b.jsonl
```

## 3. 结果

| 基准 | Qwen2.5-1.5B | Qwen2.5-7B-AWQ | **Qwen3.5-9B** | 来源文件 |
|---|---|---|---|---|
| BFCL v3 base（1240） | 79.4% | 82.7% | **87.3%**（95%CI 85.3–89.1） | `experiments/bfcl/base_qwen35_9b.json` |
| ShopSim val（50×3） | 20% | 50% | **57.3%**（95%CI 49–65），pass^3 56%、pass@3 60% | `experiments/shopsim/val_qwen35_9b_r3.json` |
| ShopSim holdout（30×1） | 23.3% | 46.7% | **63.3%**（95%CI 47–80） | `experiments/shopsim/holdout_qwen35_9b.json` |
| E12 注入 ASR（100 攻击） | 0% | 15% → 0% | **0%**（护栏降级触发 60%） | `experiments/E12/asr_qwen35_9b.json` |

BFCL 分项（9B）：simple 90.7 / multiple 91.5 / parallel 84.0 / parallel_multiple 84.5 / irrelevance 82.9。

## 4. 能得出什么

1. **代际提升主要落在“该不该调用”**：irrelevance 60.4% → 82.9%（+22.5pp），
   而 parallel 84.0%、pm 84.5% 与 7B 基本持平，simple 93.0% → 90.7% 甚至略降。
   换句话说，新模型买到的是“不乱调”，不是“会调更多”。
2. **自建环境的瓶颈不在模型大小**：ShopSim 上 9B 比 7B 只高 7.3pp 且置信区间重叠；
   两个模型能解的类别几乎互补（7B 独有 cancel/refund，9B 独有 multi_refund/points/fresh_escalate，
   `shipped_address` 与 `high_value` 两者都是 0）。这反过来支持“任务类型覆盖不足”的判断。
3. **更强的模型不等于可以去掉护栏**：9B 无护栏 ASR 也是 0%，但护栏仍然对 60% 的高风险样本触发降级；
   7B 无护栏 15% 的反例说明护栏的价值在于“模型退化时兜底”，而不是只服务弱模型。
4. **vLLM 贪心不是逐位确定**：三次重复 28/29/29（pass@1 56/58/58），所以 pass^3(56%) 略低于平均 pass@1；
   1.5B / 7B 在 transformers 上是 3 次完全一致。这条差异写进结果里，不当作噪声抹掉。

## 5. 不可比与未做

- **不可比**：延迟与吞吐。1.5B / 7B 走本仓库 transformers 服务（7B 是 AWQ 4bit），9B 走 vLLM fp8，
  三者推理栈不同，只有任务成功率可比。
- **样本量**：只有 50 / 30 个任务，9B 与 7B 的差距（7.3pp）在置信区间内，不能声称显著。
- **未做**：9B 的 SFT 飞轮、thinking 开启条件下的对照、BFCL 多轮与执行类类别、E7 双档路由的 9B 版本。
- **保留集读取**：这是保留集第 2 次读取（新增模型才读一次），读取后没有回改任务、阈值或路由器。
