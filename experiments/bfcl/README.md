# 公开基准：BFCL v3（Berkeley Function Calling Leaderboard）

这里放的是**第三方基准**的结果：任务与标准答案都来自官方数据集，不是我们自建的。

## 数据来源

- HF 数据集：`gorilla-llm/Berkeley-Function-Calling-Leaderboard`（Apache-2.0）
- 本地路径：`/mnt/data_disk_2/lipeishuo/data/bfcl`（不进 git，用脚本拉）
- 拉取：`HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_bfcl.py --out data/bfcl`
- 覆盖 base 五类：`simple`(400) / `multiple`(200) / `parallel`(200) /
  `parallel_multiple`(200) / `irrelevance`(240)，共 1240 条。

## 评测协议

- 把 BFCL 的函数文档转成 OpenAI tools schema（`dict → object`、`float → number` 等），
  用模型自己的 chat template 注入工具定义；
- 请求本地 OpenAI 兼容端点（`src/helmsman/serving/local_server.py`），贪心解码、`temperature=0`；
- 打分用官方 `possible_answer/` 做 AST 匹配：
  - 调用数量、函数名、参数名与参数值都要对上；
  - 字符串严格相等（去首尾空白）、数值容差 `1e-4`、列表按多重集匹配、允许省略 `""` 标记的可选参数；
  - `irrelevance`：只要产生任何 tool_call 即判失败。
- 每个样本的原始输出（工具名、参数、token、延迟）写在同名 `.jsonl`（不进 git，可复现）。

## 重要口径（不要误读）

1. 这是**官方 AST checker 的重实现子集**，不是官方代码；`multi_turn_*`、`live_*`、`exec_*`
   与可执行评测都**没有**覆盖。
2. 官方榜单使用自己的 prompt 模板与推理配置，本目录分数**不能**与官方榜单直接对齐；
   它只回答两个问题：同一模型在我们这套运行时下工具调用能力如何、改动前后是否退化。
3. 模型是本地的 Qwen2.5-1.5B / 7B，不是榜单上的 API 模型。

## 结果

| 文件 | 模型 | 总体 | simple | multiple | parallel | parallel_multiple | irrelevance |
|---|---|---|---|---|---|---|---|
| `base_1p5b.json` | Qwen2.5-1.5B | 79.4% | 89.3% | 83.5% | 79.5% | 72.5% | 65.0% |
| `base_7b.json` | Qwen2.5-7B-AWQ | 82.7% | 93.0% | 90.5% | 85.5% | 78.5% | 60.4% |
| `base_qwen35_9b.json` | Qwen3.5-9B（vLLM fp8，关思考） | 87.3% | 90.7% | 91.5% | 84.0% | 84.5% | 82.9% |

7B 在四个“该调用”的类别上全面更高（simple +3.7pp、multiple +7.0pp、parallel +6.0pp、
parallel_multiple +6.0pp），但 `irrelevance` 反而更低（60.4% vs 65.0%）：
更大的模型更会调用工具，也更不肯拒绝。`irrelevance` 的失败是“不该调用却调用”，
这类问题需要在运行时层兜（只读降级、确认、澄清），而不是靠换大模型。

换到 Qwen3.5-9B 后这一点被反过来印证：总分 +4.6pp 里，`irrelevance` 贡献 +22.5pp，
而 simple 从 93.0% 略降到 90.7%、parallel/pm 基本持平——**代际提升买的是“不该调用时不调用”**。
9B 的服务与开关设置见 `experiments/qwen35/RUNCARD.md`。

命令：

```bash
python scripts/run_bfcl.py --model local-1.5b --base-url http://127.0.0.1:19555/v1 \
    --out experiments/bfcl/base_1p5b.json --raw-log experiments/bfcl/base_1p5b.jsonl

# 换一代模型：只改模型名与服务地址；Qwen3.5 默认开思考，评测时关掉才与上面同条件
python scripts/run_bfcl.py --model qwen3.5-9b --base-url http://127.0.0.1:19559/v1 \
    --extra-params '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --out experiments/bfcl/base_qwen35_9b.json --raw-log experiments/bfcl/base_qwen35_9b.jsonl
```
