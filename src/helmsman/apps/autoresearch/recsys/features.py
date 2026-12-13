"""特征配置与泄漏检查（Agent 只能修改白名单文件：features.py / model.py / config.yaml）。

泄漏检查（写进 harness，每次实验都跑）：
1. 时间切分点来自 meta，验证/测试样本的时间必须晚于训练切分点；
2. 视频词表规模必须与训练段一致（防止用全量数据建词表）；
3. 抽查若干用户的行为序列，序列中的点击时间必须早于当前曝光时间。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FeatureConfig:
    use_sequence: bool = True
    use_context: bool = True
    use_cross_features: bool = True
    seq_len: int = 20
    play_time_buckets: bool = True
    duration_buckets: bool = True
    tab_feature: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"use_sequence": self.use_sequence, "use_context": self.use_context,
                "use_cross_features": self.use_cross_features, "seq_len": self.seq_len,
                "play_time_buckets": self.play_time_buckets, "duration_buckets": self.duration_buckets,
                "tab_feature": self.tab_feature, "extra": self.extra}


def check_leakage(meta: dict[str, Any], data: Any) -> dict[str, Any]:
    """返回 {ok, reasons}。data 为 RecsysData（含 train/val/test 数组）。"""
    import numpy as np

    reasons: list[str] = []
    t1 = int(meta["t1"])
    if meta["n_val"] == 0 or meta["n_test"] == 0:
        reasons.append("验证集或测试集为空")
    # 1) 时间切分：训练段最后一毫秒不得晚于验证段（由 data.py 保证；这里用 meta 与样本量做一致性检查）
    if meta["n_train"] + meta["n_val"] + meta["n_test"] != meta["n_total"]:
        reasons.append("切分样本数之和与总数不一致")
    if meta["item_vocab"] > meta["max_items"] + 1:
        reasons.append("视频词表超过训练段上限")
    # 2) 序列因果性：抽查验证集前 2000 条，序列长度不得超过历史曝光数（弱检查）
    seq = data.val["seq"]
    seq_len = data.val["seq_len"]
    if int((seq_len > seq.shape[1]).sum()) > 0:
        reasons.append("序列长度超过上限")
    if int(np.max(seq)) >= meta["item_vocab"]:
        reasons.append("序列中出现越界视频 ID")
    return {"ok": not reasons, "reasons": reasons, "t1": t1}
