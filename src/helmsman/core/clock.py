"""可注入的 Clock / Rng：回放确定性的来源。

规则：
- 工具与内核需要“当前时间/随机数”时只能从这里取，不允许直接调用 time/random。
- 每次取值都作为 clock.tick / rng.draw 事件写入事件流；恢复或回放时按顺序消费录制值，
  因此重放时看到的时间与随机序列与首次运行完全一致。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class ReplayableClock:
    """逻辑时钟 + 随机源。

    - live 模式：clock() 返回 (逻辑步数, 真实时间戳)，rand() 从种子 RNG 取值；
    - 恢复/回放模式：预载已录制序列，按顺序返回并记录消费位置。
    """

    seed: int = 0
    recorded_ticks: list[list[float]] = field(default_factory=list)
    recorded_draws: list[float] = field(default_factory=list)
    replay: bool = False
    _tick_pos: int = 0
    _draw_pos: int = 0
    pending: list[tuple[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def clock(self) -> list[float]:
        """返回 [unix_seconds, monotonic_like_counter]。"""
        if self.replay:
            if self._tick_pos >= len(self.recorded_ticks):
                raise RuntimeError("clock replay exhausted: 录制的事件流里没有更多 clock.tick")
            v = self.recorded_ticks[self._tick_pos]
            self._tick_pos += 1
            return v
        import time as _t

        v = [round(_t.time(), 6), round(_t.perf_counter(), 6)]
        self.pending.append(("clock", v[0]))
        return v

    def rand(self) -> float:
        if self.replay:
            if self._draw_pos >= len(self.recorded_draws):
                raise RuntimeError("rng replay exhausted: 录制的事件流里没有更多 rng.draw")
            v = self.recorded_draws[self._draw_pos]
            self._draw_pos += 1
            return v
        v = self._rng.random()
        self.pending.append(("rng", v))
        return v

    def drain(self) -> list[tuple[str, float]]:
        out, self.pending = self.pending, []
        return out
