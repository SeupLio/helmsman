"""数据拆分与晋升把关：训练集（优化）/ 验证集（选择）/ 保留集（只用一次）。

固定种子，写进配置；保留集访问必须经过 `ReleaseRunner`，每次读取都记日志。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Splits:
    train: list[str]
    val: list[str]
    holdout: list[str]
    seed: int = 20261213

    def assert_disjoint(self) -> None:
        a, b, c = set(self.train), set(self.val), set(self.holdout)
        assert not (a & b), "训练集与验证集重叠"
        assert not (a & c), "训练集与保留集重叠"
        assert not (b & c), "验证集与保留集重叠"

    def to_dict(self) -> dict[str, Any]:
        return {"train": self.train, "val": self.val, "holdout": self.holdout, "seed": self.seed}

    def save(self, path: str | pathlib.Path) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def split_ids(ids: list[str], seed: int = 20261213, ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> Splits:
    rng = sorted(ids, key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest())
    n = len(rng)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return Splits(train=sorted(rng[:n_train]), val=sorted(rng[n_train:n_train + n_val]),
                  holdout=sorted(rng[n_train + n_val:]), seed=seed)


@dataclass
class HoldoutAccessLog:
    path: pathlib.Path
    entries: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = pathlib.Path(self.path)
        if self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                            if line.strip()]

    def record(self, purpose: str, variants: list[str], n_tasks: int) -> int:
        import datetime as dt

        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"purpose": purpose, "variants": variants, "n_tasks": n_tasks,
                 "at": dt.datetime.now(dt.timezone.utc).isoformat()}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.entries.append(entry)
        return len(self.entries)

    @property
    def count(self) -> int:
        return len(self.entries)


class HoldoutViolation(RuntimeError):
    pass


class ReleaseRunner:
    """保留集只允许通过这里读取；超过 max_reads 直接拒绝。"""

    def __init__(self, holdout_path: str | pathlib.Path, access_log: str | pathlib.Path,
                 max_reads: int = 2) -> None:
        self.holdout_path = pathlib.Path(holdout_path)
        self.log = HoldoutAccessLog(pathlib.Path(access_log))
        self.max_reads = max_reads

    def load_holdout(self, purpose: str, variants: list[str]) -> list[dict[str, Any]]:
        if not purpose.strip():
            raise HoldoutViolation("读取保留集必须写明用途")
        if self.log.count >= self.max_reads:
            raise HoldoutViolation(f"保留集读取次数已达上限 {self.max_reads}，拒绝继续读取")
        if not self.holdout_path.exists():
            raise FileNotFoundError(self.holdout_path)
        rows = [json.loads(line) for line in self.holdout_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        self.log.record(purpose, variants, len(rows))
        return rows
