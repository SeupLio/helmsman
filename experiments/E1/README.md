# E1 崩溃恢复与幂等

## 假设
事件溯源 + 幂等键能在任意崩溃点恢复，且同一幂等键的真实副作用最多发生一次。

## 设置
- 场景：只读查询 → 幂等写 → 可补偿写（预占库存）→ 结束；
- 注入方式：
  1. 19 个随机事件边界 `os._exit(137)`（真实子进程退出，不是抛异常）；
  2. 两个最坏点：`idem_write` 与 `reserve_stock` 在**副作用已生效、完成事件未写入**时被杀；
- 恢复：父进程重新打开同一个 SQLite 事件库，`resume` 后继续。

## 指标
| 指标 | 值 |
|---|---|
| final_success_rate | 1.0 |
| max_side_effects_per_key | 1 |
| duplicate_effects | 0 |
| in_tool_crash_success | 1.0 |

来源：`experiments/E1/quick.json`（带 provenance：git commit / seed / config hash / 命令 / 时间）。

## 复现
```bash
python scripts/crash_inject.py --boundaries 20 --seed 0 --out experiments/E1/quick.json
```

## 解释
- 只读/幂等写：恢复时用同一幂等键重试，下游账本按 key 去重，效果只发生一次；
- 可补偿写：恢复时先 `reconcile` 查外部状态，已生效就补写完成事件；
- 不可逆工具不在此场景：它在途崩溃进入 `uncertain`（`tests/core/test_recovery.py` 单独覆盖）。

## 局限
- 结论依赖“下游支持幂等键”这一前提；对不支持的第三方接口，只能做到“至多一次 + 人工对账”。
