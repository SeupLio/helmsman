"""推荐指标：AUC / LogLoss / GAUC（按用户分组的加权 AUC）。"""
from __future__ import annotations

import numpy as np


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # 处理并列分数：用平均秩
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    sum_pos = ranks[y_true == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def logloss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gauc(y_true: np.ndarray, y_score: np.ndarray, user_ids: np.ndarray) -> float:
    """按用户加权（权重 = 该用户样本数）的 AUC；只统计同时有正负样本的用户。"""
    total_w, acc = 0.0, 0.0
    for u in np.unique(user_ids):
        mask = user_ids == u
        yt, ys = y_true[mask], y_score[mask]
        if len(np.unique(yt)) < 2:
            continue
        w = float(len(yt))
        acc += auc(yt, ys) * w
        total_w += w
    return acc / total_w if total_w else 0.5


def evaluate_all(y_true: np.ndarray, y_prob: np.ndarray, user_ids: np.ndarray) -> dict[str, float]:
    return {"auc": auc(y_true, y_prob), "logloss": logloss(y_true, y_prob),
            "gauc": gauc(y_true, y_prob, user_ids),
            "ctr_pred": float(np.mean(y_prob)), "ctr_true": float(np.mean(y_true)), "n": int(len(y_true))}
