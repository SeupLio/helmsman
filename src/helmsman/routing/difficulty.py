"""难度路由：离线分类器（逻辑回归 + 校准）+ 阈值扫描的成本—质量帕累托。

标签来自客观判定：小模型在 ShopSim 任务上是否被检查器判为成功。
特征：任务文本哈希嵌入、工具数、指令长度、历史相似任务成功率（kNN）、预估步数。
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

EMB_DIM = 64


def task_embedding(text: str, dim: int = EMB_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    s = text.lower()
    grams = [s[i:i + 2] for i in range(len(s) - 1)] + list(s.split())
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "big")
        v[h % dim] += 1.0 if (h >> 31) & 1 else -1.0
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


@dataclass
class TaskFeatures:
    task_id: str
    embedding: list[float]
    n_tools: int
    instruction_len: int
    knn_success: float
    est_steps: int
    difficulty_hint: int = 0

    def vector(self) -> np.ndarray:
        return np.concatenate([
            np.asarray(self.embedding, dtype=np.float32),
            np.asarray([self.n_tools / 10.0, self.instruction_len / 100.0, self.knn_success,
                        self.est_steps / 10.0, self.difficulty_hint / 3.0], dtype=np.float32)])

    @property
    def dim(self) -> int:
        return len(self.embedding) + 5


def estimate_steps(text: str) -> int:
    """粗估步数：查询类 2 步；写操作每出现一个关键词 +1。"""
    kws = ["退款", "取消", "改地址", "积分", "注销", "工单", "生鲜", "下单", "库存"]
    return 2 + sum(1 for k in kws if k in text)


def build_features(task_id: str, instruction: str, n_tools: int, history: list[tuple[list[float], bool]],
                   difficulty_hint: int = 0, k: int = 5) -> TaskFeatures:
    emb = task_embedding(instruction)
    knn = 0.5
    if history:
        sims = []
        for h_emb, ok in history:
            v = np.asarray(h_emb, dtype=np.float32)
            denom = max(float(np.linalg.norm(v)), 1e-6)
            sims.append((float(np.dot(emb, v)) / denom, ok))
        sims.sort(reverse=True, key=lambda x: x[0])
        top = sims[:k]
        knn = sum(1.0 for _, ok in top if ok) / len(top)
    return TaskFeatures(task_id=task_id, embedding=emb.tolist(), n_tools=n_tools,
                        instruction_len=len(instruction), knn_success=knn,
                        est_steps=estimate_steps(instruction), difficulty_hint=difficulty_hint)


@dataclass
class RouterDecision:
    tier: str
    p_success: float
    reason: str


@dataclass
class ParetoPoint:
    threshold: float
    small_ratio: float
    quality: float
    cost: float
    n: int


@dataclass
class TrainedRouter:
    model: Any
    feature_dim: int
    tiers: tuple[str, str] = ("local-7b", "frontier-api")
    metrics: dict[str, Any] = field(default_factory=dict)

    def p_success(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))[:, 1]

    def choose(self, f: TaskFeatures, threshold: float = 0.6) -> RouterDecision:
        p = float(self.p_success(f.vector().reshape(1, -1))[0])
        tier = self.tiers[0] if p >= threshold else self.tiers[1]
        return RouterDecision(tier=tier, p_success=p,
                              reason=f"P(小模型成功)={p:.3f} {'≥' if p >= threshold else '<'} 阈值 {threshold}")


def train_router(samples: list[tuple[TaskFeatures, bool]], tiers: tuple[str, str] = ("local-7b", "frontier-api"),
                 seed: int = 0) -> TrainedRouter:
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV

    X = np.vstack([f.vector() for f, _ in samples])
    y = np.asarray([1 if ok else 0 for _, ok in samples])
    base = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    try:
        model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        model.fit(X, y)
    except Exception:  # noqa: BLE001  样本太少时退化为未校准
        base.fit(X, y)
        model = base
    return TrainedRouter(model=model, feature_dim=X.shape[1], tiers=tiers)


def pareto_sweep(router: TrainedRouter, samples: list[tuple[TaskFeatures, bool]],
                 cost_by_tier: dict[str, float], thresholds: list[float] | None = None) -> list[ParetoPoint]:
    """对每个阈值计算：小模型占比、总体成功率（质量）、平均成本。"""
    thresholds = thresholds or [i / 20 for i in range(1, 20)]
    X = np.vstack([f.vector() for f, _ in samples])
    p = router.p_success(X)
    small, big = router.tiers
    # 小模型成功率按标签估计，大模型按 1.0 估计（可被真实记录覆盖）
    small_rate = float(np.mean([ok for _, ok in samples])) if samples else 0.0
    points = []
    for t in thresholds:
        use_small = p >= t
        quality = float(np.mean(np.where(use_small, p, 1.0)))
        cost = float(np.mean(np.where(use_small, cost_by_tier[small], cost_by_tier[big])))
        points.append(ParetoPoint(threshold=t, small_ratio=float(np.mean(use_small)), quality=quality,
                                  cost=cost, n=len(samples)))
    return points


def select_operating_point(points: list[ParetoPoint], max_quality_drop: float = 0.02) -> ParetoPoint:
    """在质量下降不超过阈值的约束下选成本最低的工作点。"""
    best_q = max(p.quality for p in points)
    feasible = [p for p in points if p.quality >= best_q - max_quality_drop]
    return min(feasible, key=lambda p: p.cost) if feasible else min(points, key=lambda p: p.cost)
