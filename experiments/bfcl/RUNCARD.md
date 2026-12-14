# Run card：BFCL v3 base（第三方任务 + 标准答案）

- **基准**：BFCL v3 base，HF 数据集 `gorilla-llm/Berkeley-Function-Calling-Leaderboard`
  commit `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`，切分 base，1240 条
  （simple 400 / multiple 200 / parallel 200 / parallel_multiple 200 / irrelevance 240）
- **评分**：`src/helmsman/bench/bfcl.py`（官方 AST checker 的重实现子集），
  sha256 记录在 `bench/registry.yaml`；`python scripts/check_bench.py` 校验
- **被测系统**：Helmsman 事件溯源运行时 + 本地 OpenAI 兼容服务（`serving/local_server.py`）
  - 1.5B：commit `97b2ef9`，`experiments/bfcl/base_1p5b.json`
  - 7B：commit `cef8a88`，`experiments/bfcl/base_7b.json`
  - 9B（Qwen3.5，vLLM fp8）：commit `80ff5ff`，`experiments/bfcl/base_qwen35_9b.json`，
    设置见 `experiments/qwen35/RUNCARD.md`
- **对照**：同一套适配器下的两个档位；不是官方榜单成绩
- **底座模型**：Qwen2.5-1.5B-Instruct / Qwen2.5-7B-Instruct-AWQ（4bit）
  解码：贪心，`temperature=0`，`max_tokens=512`，一次调用
- **重复次数**：1（贪心解码无采样方差）；随机种子：0
- **结果**：
  - 1.5B：总体 **79.4%**（simple 89.3 / multiple 83.5 / parallel 79.5 / pm 72.5 / irrelevance 65.0）
  - 7B：总体 **82.7%**（simple 93.0 / multiple 90.5 / parallel 85.5 / pm 78.5 / irrelevance 60.4）
  - 9B：总体 **87.3%**（95%CI 85.3–89.1；simple 90.7 / multiple 91.5 / parallel 84.0 / pm 84.5 / irrelevance 82.9）
- **成本**：单卡 A100，1.5B 约 21 分钟 / 7B 约 58 分钟（串行）
- **官方基线复现**：未做（官方脚本需要 GitHub 与执行式评测环境，本网络不可达）
- **测试切分读取记录**：不适用（BFCL base 是公开评测集，不是保留集）
- **原始轨迹**：`experiments/bfcl/base_1p5b.jsonl`、`base_7b.jsonl`（样本级工具调用、token、延迟）
- **已知局限**：
  1. 评分器是重实现，prompt 用模型 chat template，**不能与公开榜单对齐**；
  2. 只覆盖 base 五类，`live_*` / `multi_turn_*` / `exec_*` 未覆盖；
  3. 7B 是 AWQ 4bit，与 bf16 可能有小幅差异。
