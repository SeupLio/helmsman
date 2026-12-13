# E11 数据飞轮

## 已完成
- 轨迹 → SFT：成功轨迹（客观检查器判定）转 Qwen 风格 messages（system/user/assistant tool_calls/tool）；
- 轨迹 → DPO：同一任务“成功 vs 失败”配成偏好对；
- 去重：同一任务保留“成功且轮数最少”的轨迹；
- 去泄漏：训练任务 ID 与验证/保留集无交集；输出 n-gram 重叠率。

## 未完成（如实标注）
- SFT/DPO 的实际训练与“训练前后成功率对比”：依赖 ShopSim 评测产生足够成功轨迹；
- GRPO：未开始。

## 复现
```bash
python -m pytest tests/flywheel -q
python - <<'PY'
from helmsman.flywheel.build_data import build_from_eval_dir, leakage_check
r = build_from_eval_dir("runs/shopsim_eval", "experiments/shopsim/val.jsonl",
                        system_prompt="...", out_dir="experiments/E11",
                        exclude_task_ids={"val_0001"})
print(r)
PY
```
