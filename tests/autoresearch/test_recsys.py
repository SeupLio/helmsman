"""AutoResearch 测试：指标正确性、时间切分与因果序列、harness 白名单与预算。"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from helmsman.apps.autoresearch.harness import BudgetExceeded, ExperimentHarness, RejectedPatch
from helmsman.apps.autoresearch.recsys.data import build_arrays
from helmsman.apps.autoresearch.recsys.features import FeatureConfig, check_leakage
from helmsman.apps.autoresearch.recsys.metrics import auc, gauc, logloss


def test_auc_perfect_and_random() -> None:
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert 0.4 < auc(y, np.array([0.5, 0.5, 0.5, 0.5])) < 0.6


def test_gauc_weights_by_user() -> None:
    y = np.array([1, 0, 1, 0, 1, 0])
    score = np.array([0.9, 0.1, 0.9, 0.1, 0.2, 0.8])
    users = np.array([1, 1, 1, 1, 2, 2])
    v = gauc(y, score, users)
    assert 0.0 <= v <= 1.0
    # 用户 1 完全正确、用户 2 完全错误 → 加权后应介于两者之间
    assert v < 1.0


def test_logloss_bounds() -> None:
    y = np.array([1, 0])
    assert logloss(y, np.array([0.99, 0.01])) < 0.02
    assert logloss(y, np.array([0.5, 0.5])) > 0.6


def test_build_arrays_uses_only_past_clicks() -> None:
    import pandas as pd

    df = pd.DataFrame({
        "user_id": [1, 1, 1], "video_id": [10, 20, 30], "time_ms": [100, 200, 300],
        "is_click": [1, 0, 1], "hourmin": [900, 1000, 1100], "play_time_ms": [1000, 0, 2000],
        "duration_ms": [10000, 10000, 10000], "tab": [0, 0, 0], "is_rand": [0, 0, 0],
    })
    item_map = {10: 1, 20: 2, 30: 3}
    user_map = {1: 1}
    arr = build_arrays(df, item_map, user_map)
    assert arr["seq_len"].tolist() == [0, 1, 1]
    assert arr["seq"][1][0] == 1          # 第二条只能看到第一条的点击（video 10）
    assert arr["seq"][2][0] == 1          # 第二条未点击，不进入历史
    assert arr["label"].tolist() == [1, 0, 1]


def test_leakage_check_detects_bad_vocab() -> None:
    from typing import ClassVar

    class Dummy:
        val: ClassVar[dict] = {"seq": np.zeros((2, 4), dtype=np.int32),
                               "seq_len": np.zeros(2, dtype=np.int32)}

    meta = {"t1": 1, "n_val": 1, "n_test": 1, "n_train": 1, "n_total": 3, "item_vocab": 10, "max_items": 5}
    out = check_leakage(meta, Dummy())
    assert not out["ok"]
    assert any("词表" in r for r in out["reasons"])


def test_harness_rejects_non_whitelisted_patch(tmp_path: pathlib.Path) -> None:
    h = ExperimentHarness("/tmp/none.npz", budget_gpu_minutes=1, workdir=tmp_path / "w",
                          lineage_path=tmp_path / "l.jsonl")
    sb = h._sandbox("x")  # noqa: SLF001
    with pytest.raises(RejectedPatch):
        h.apply_patch(sb, {"src/helmsman/core/kernel.py": "# hack"})


def test_harness_allows_config_patch(tmp_path: pathlib.Path) -> None:
    h = ExperimentHarness("/tmp/none.npz", budget_gpu_minutes=1, workdir=tmp_path / "w",
                          lineage_path=tmp_path / "l.jsonl")
    sb = h._sandbox("x")  # noqa: SLF001
    diff = h.apply_patch(sb, {"configs/recsys/din.yaml": "model:\n  model_type: din\n"})
    assert "model_type" in diff


def test_harness_budget_exceeded(tmp_path: pathlib.Path) -> None:
    h = ExperimentHarness("/tmp/none.npz", budget_gpu_minutes=0.0, workdir=tmp_path / "w",
                          lineage_path=tmp_path / "l.jsonl")
    with pytest.raises(BudgetExceeded):
        h.run("random", "configs/recsys/din.yaml")


def test_feature_config_roundtrip() -> None:
    c = FeatureConfig(use_sequence=False, seq_len=10)
    d = c.to_dict()
    assert d["use_sequence"] is False and d["seq_len"] == 10
