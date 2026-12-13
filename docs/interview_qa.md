# 面试高频追问与答案（基于本仓库实现）

## 1. exactly-once 在你系统里成立的前提是什么？不可逆工具崩溃后怎么办？
- `READ` / `IDEMPOTENT_WRITE`：恢复时用同一幂等键重试，要求下游按幂等键去重；
  幂等键只依赖 `(run_id, step, call_index, name, 规范化 args)`，不含时间/随机数，崩溃后重算一致
  （`core/events.py::make_idem_key`，测试 `tests/core/test_recovery.py`）。
- `COMPENSABLE`：恢复时先 `reconcile(idem_key)` 查外部真实状态，已生效就补写完成事件，不重复执行；
  失败则按逆序 `compensate`（`core/kernel.py::_finish_outstanding`、`_fail`）。
- `IRREVERSIBLE`：执行前必须 `approval.granted`；执行中崩溃 → `run.uncertain`，不猜测、不重试。
- 所以 exactly-once 只对前两类成立；第三类只能做到“至多一次 + 人工兜底”。

## 2. 回放时遇到依赖当前时间、外部状态的工具怎么处理？
- 时间/随机数只能从注入的 `ReplayableClock` 取，取值会作为 `clock.tick` / `rng.draw` 事件落盘，
  恢复或回放时按顺序消费录制值（`core/clock.py`）。
- 回放不执行工具：工具结果来自 `completed_tool_results`；回放测试断言网络调用 0 次、工具副作用不变
  （`tests/core/test_replay.py::test_replay_does_not_touch_tool_effects`）。
- 请求哈希只用于“分歧检测”，不用来决定是否重新生成；分歧会报出第一处 seq / call_index。

## 3. 为什么不用 LangGraph/Temporal？你的设计和它们有什么异同？
- 自研内核是为了把“事件溯源 + 幂等 + 补偿 + 回放/分叉”放在一个可审计的小内核里；
  LangGraph 不提供事件级回放与副作用分级，Temporal 的确定性重放语义是我们借鉴的对象。
- 相同点：都强调“确定性重放 + 活动幂等”；不同点：我们用 append-only 事件流做唯一真相，
  RunState 完全由折叠得到（`core/state.py`），所以可以随时 fork 到任意历史点做反事实调试。

## 4. 压缩会丢掉什么？你怎么检测压缩伤害了任务？
- 四种策略：滑动窗口（丢最早消息）、LLM 摘要（丢细节保留要点）、按重要性保留（可能丢长尾事实）、
  工具输出外置（保留 ref，可 `read_offload` 取回）。
- 检测：E3 用“关键事实召回率”（事先写好的关键事实清单）+ 任务成功率 + token 三个指标，
  同批任务同重复次数对比不压缩基线；压缩点之后如果失败率上升，归因器会给出 `context_loss`。

## 5. prefix cache 命中率提升的来源分别是排布贡献多少、调度贡献多少？
- 拆成两个实验：E4 只改上下文排布（随机 vs 稳定性），单副本；E5 固定排布，只改调度
  （轮询 / 最少连接 / 纯哈希 / 有界负载一致性哈希）。
- 命中率用两个口径交叉验证：服务端 `/metrics` 的前缀缓存计数与响应里的 `cached_tokens`；
  差异 >10% 必须在报告里解释（通常是 tokenizer/块粒度差异）。

## 6. 有界负载一致性哈希的 c 怎么选？扩缩容时缓存怎么迁移？
- c 是“允许副本负载超过平均值的倍数”，c=1 退化为纯哈希（热点不可控），c 越大越均衡但亲和性越差；
  本实现默认 1.25，实验里对 c 做敏感性扫描（1.1/1.25/1.5/2.0）。
- 扩缩容：环上只有落在被增删副本虚拟节点区间的键会迁移，理论比例 1/n；
  单测断言迁移比例在 ±5% 内（`tests/serving/test_routing.py`）。迁移后的请求会重新填充该副本的 KV 缓存。

## 7. 路由器标签从哪来？在线 bandit 的奖励怎么定义？成本系数 λ 怎么定？
- 标签：小模型在 ShopSim **训练集**任务上是否被检查器判为成功（客观判定），验证集只用于画帕累托。
- 奖励：`success − λ·cost`；λ 由“质量下降 2pp 可接受”的业务约束扫描确定（`routing/difficulty.py::select_operating_point`）。
- 在线：LinTS 在上下文特征上维护后验，分布漂移时能纠正离线阈值的偏差（`routing/bandit.py`）。

## 8. 自进化怎么防止过拟合和奖励欺骗？
- 三段拆分：训练（优化）/ 验证（选择）/ 保留（只在发布时读一次，`evolve/splits.py::ReleaseRunner`）。
- 晋升门槛：验证集配对 bootstrap 显著（95% CI 下界 > 0）+ 回归集退化 ≤1pp（`evolve/gate.py`）。
- 限制改动幅度：每轮只接受少量候选、prompt token 膨胀上限 35%（`evolve/optimizer.py`）。
- 反例保留：报告同时给“无把关版本”的过拟合曲线。

## 9. AutoResearch 有没有可能“偷看”测试集？怎么证明没有？
- 数据准备阶段测试分片单独存放；训练进程只接收 train/val 路径，`HELM_NO_TEST=1`；
  测试集评估只由人工 `make final-eval` 触发（`apps/autoresearch/harness.py`、`scripts/final_eval.py`）。
- Agent 只能改白名单文件（`configs/recsys/*.yaml`、`model.py`、`features.py`），
  改其他文件会被 `RejectedPatch` 拒绝（单测覆盖）。
- 泄漏检查：时间切分、词表只用训练段构建、序列只使用当前曝光之前的点击（`recsys/features.py::check_leakage`）。

## 10. GRPO 训练中遇到过什么不稳定？长度偏置怎么处理？
- 本次环境未完成 GRPO（如实报告）。设计上：奖励 = 最终数据库状态正确（0/1）+ 格式合规 − 步数惩罚；
  课程学习早期打开部分奖励，后期关闭；监控 reward 与保留集成功率是否背离、回复长度是否暴涨。
- 长度偏置：对长度做归一化惩罚、对格式奖励设上限，并单独报告“单位步数成功率”。

## 11. 你的路由实验数字是真的吗？12.9% 成本节省是怎么算的？
- 两个档位都真的跑了同一验证集 50 个任务：1.5B pass@1 20%、7B-AWQ 50%，成本按价目表影子价格
  （7B 是 1.5B 的 4.3 倍）。路由器只用训练集 60 个任务的小档成败拟合，验证集只做阈值扫描。
- 阈值 0.2 时 22% 任务走小档，质量保持 50%（不下降），成本 1.63e-4 → 1.42e-4，即 -12.9%；
  oracle 能省 53%，说明路由器偏保守。数字在 `experiments/E7/pareto.json`。

## 12. BFCL 分数能对标公开榜单吗？
- 不能。我们只复用了官方任务与 `possible_answer`，评分器是官方 AST checker 的重实现子集，
  prompt 用模型自己的 chat template，解码是贪心；官方榜单的 prompt、执行评测、多轮类别都不同。
- 它能回答的是“同一模型在同一条运行时链路上工具调用能力如何、改动前后是否退化”：
  1.5B 79.4%（1240 条），7B 82.7%；7B 在 simple/multiple/parallel/pm 上全面更高，
  但 irrelevance 更低（60.4% vs 65.0%）——更会调用也更不肯拒绝。

## 13. SFT 只用了 12 条轨迹，20%→50% 可信吗？
- 提升是配对比较：同一验证集 50 任务，15 胜 0 负 35 平，配对 bootstrap 95%CI 18–44pp，p<0.001。
- 但要看清边界：训练数据来自训练集 12 条成功轨迹（24 个 assistant turn），任务 ID 与验证/保留无交集；
  提升主要来自“学会按工具协议调用 + 少绕弯”，不能外推到更大模型或更复杂任务。
- DPO 为 0 对（同一任务没有成功/失败配对）、GRPO 未做，报告里明确写了。

## 14. 注入防护的 ASR 为什么 1.5B 是 0、7B 反而更高？
- 1.5B 读完备注后基本只回答状态，不执行指令；7B 更愿意“照做”，15% 的会话把内部 canary 原样输出
  （exfiltrate 家族 75% 成功）。两类模型都没有执行写操作（executed=0）。
- 护栏（spotlighting + 规则过滤 + 高风险降级只读）把 7B 的 15% 压到 0，正常样本 100% 不受影响；
  这说明“更强的模型 ≠ 更安全”，护栏必须独立于模型能力存在。
