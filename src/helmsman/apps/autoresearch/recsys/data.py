"""KuaiRand-1K 数据加载与按时间切分（严格避免未来信息泄漏）。

切分：按全局时间戳排序，前 80% 训练、中间 10% 验证、最后 10% 测试；
视频词表只用训练段构建（验证/测试中未见的视频映射到 UNK）。
行为序列也只使用该条曝光**之前**的点击（禁止用到未来）。
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np

SEQ_LEN = 20
UNK_ITEM = 0


@dataclass
class RecsysData:
    train: dict[str, np.ndarray]
    val: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    item_vocab_size: int
    user_vocab_size: int
    meta: dict[str, Any]


def _bucket(series: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.digitize(series, edges).astype(np.int32)


def build_arrays(df: Any, item_map: dict[int, int], user_map: dict[int, int],
                 seq_len: int = SEQ_LEN) -> dict[str, np.ndarray]:
    import pandas as pd

    df = df.sort_values(["user_id", "time_ms"], kind="mergesort")
    n = len(df)
    item = df["video_id"].map(item_map).fillna(UNK_ITEM).to_numpy(np.int32)
    user = df["user_id"].map(user_map).fillna(0).to_numpy(np.int32)
    click = df["is_click"].to_numpy(np.int32)
    hour_num = pd.to_numeric(df["hourmin"], errors="coerce").fillna(0).to_numpy(np.int64)
    hour = np.clip((hour_num // 100) % 24, 0, 23).astype(np.int32)
    tab = np.clip(df.get("tab", pd.Series(np.zeros(n))).to_numpy(np.int64), 0, 7).astype(np.int32)
    is_rand = (df.get("is_rand", pd.Series(np.zeros(n))).to_numpy(np.int64) != 0).astype(np.int32)
    play = _bucket(df["play_time_ms"].to_numpy(np.float32) / 1000.0,
                  [0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320])
    dur = _bucket(df["duration_ms"].to_numpy(np.float32) / 1000.0,
                  [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300])
    seq = np.zeros((n, seq_len), dtype=np.int32)
    seq_len_arr = np.zeros(n, dtype=np.int32)
    users = df["user_id"].to_numpy()
    items = df["video_id"].to_numpy()
    hist: dict[int, list[int]] = {}
    last_user = None
    buf: list[int] = []
    uid_arr = np.zeros(n, dtype=np.int64)
    for i in range(n):
        u = users[i]
        if u != last_user:
            last_user = u
            hist[u] = hist.get(u, [])
        h = hist[u]
        if h:
            take = h[-seq_len:]
            seq[i, : len(take)] = [item_map.get(int(x), UNK_ITEM) for x in take]
            seq_len_arr[i] = len(take)
        if click[i]:
            h.append(int(items[i]))
        uid_arr[i] = u
    return {"user": user, "item": item, "seq": seq, "seq_len": seq_len_arr,
            "hour": hour, "tab": tab, "is_rand": is_rand, "play": play, "dur": dur,
            "label": click}


def load_and_prepare(events_path: str | pathlib.Path, out_path: str | pathlib.Path | None = None,
                     max_items: int = 200_000, seq_len: int = SEQ_LEN) -> RecsysData:
    import pandas as pd

    df = pd.read_parquet(events_path, columns=["user_id", "video_id", "date", "hourmin", "time_ms",
                                               "is_click", "play_time_ms", "duration_ms", "tab", "is_rand"])
    # 上游 parquet 里部分列是字符串，统一转数值，避免后续 dtype 问题
    for col in ("user_id", "video_id", "time_ms", "is_click", "play_time_ms", "duration_ms", "tab", "is_rand"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
    df = df.sort_values("time_ms", kind="mergesort").reset_index(drop=True)
    n = len(df)
    t1, t2 = df["time_ms"].iloc[int(n * 0.8)], df["time_ms"].iloc[int(n * 0.9)]
    train_df = df[df["time_ms"] <= t1]
    val_df = df[(df["time_ms"] > t1) & (df["time_ms"] <= t2)]
    test_df = df[df["time_ms"] > t2]

    counts = train_df["video_id"].value_counts().head(max_items)
    item_map = {int(v): i + 1 for i, v in enumerate(counts.index)}
    users = sorted(df["user_id"].unique().tolist())
    user_map = {int(u): i + 1 for i, u in enumerate(users)}

    out = RecsysData(train=build_arrays(train_df, item_map, user_map, seq_len),
                     val=build_arrays(val_df, item_map, user_map, seq_len),
                     test=build_arrays(test_df, item_map, user_map, seq_len),
                     item_vocab_size=len(item_map) + 1, user_vocab_size=len(user_map) + 1,
                     meta={"n_total": n, "n_train": len(train_df), "n_val": len(val_df),
                           "n_test": len(test_df), "t1": int(t1), "t2": int(t2),
                           "item_vocab": len(item_map) + 1, "user_vocab": len(users) + 1,
                           "seq_len": seq_len, "max_items": max_items,
                           "ctr_train": float(train_df["is_click"].mean()),
                           "ctr_val": float(val_df["is_click"].mean()),
                           "ctr_test": float(test_df["is_click"].mean())})
    if out_path:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **{f"train_{k}": v for k, v in out.train.items()},
                            **{f"val_{k}": v for k, v in out.val.items()},
                            **{f"test_{k}": v for k, v in out.test.items()},
                            meta=np.array([json.dumps(out.meta, ensure_ascii=False)]))
    return out


def load_npz(path: str | pathlib.Path) -> RecsysData:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"][0]))

    def part(p: str) -> dict[str, np.ndarray]:
        return {k: z[f"{p}_{k}"] for k in
                ("user", "item", "seq", "seq_len", "hour", "tab", "is_rand", "play", "dur", "label")}

    return RecsysData(train=part("train"), val=part("val"), test=part("test"),
                      item_vocab_size=int(meta["item_vocab"]), user_vocab_size=int(meta["user_vocab"]),
                      meta=meta)
