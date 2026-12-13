"""推荐模型：DIN（Deep Interest Network）与 DCN-v2 基线，共享特征编码。

模型结构保持小而可读（面试时能逐行讲）：Embedding → 特征交互/序列注意力 → MLP → sigmoid。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    model_type: str = "din"            # din | dcnv2
    emb_dim: int = 16
    hidden: list[int] = field(default_factory=lambda: [128, 64])
    seq_len: int = 20
    dropout: float = 0.1
    cross_layers: int = 2
    use_sequence: bool = True
    use_context: bool = True
    weight_decay: float = 1e-5
    lr: float = 1e-3
    batch_size: int = 1024
    epochs: int = 3
    num_workers: int = 4


class EmbeddingBank(nn.Module):
    def __init__(self, item_vocab: int, user_vocab: int, dim: int, seq_len: int) -> None:
        super().__init__()
        self.item = nn.Embedding(item_vocab, dim, padding_idx=0)
        self.user = nn.Embedding(user_vocab, dim, padding_idx=0)
        self.hour = nn.Embedding(24, dim // 2)
        self.tab = nn.Embedding(8, dim // 2)
        self.play = nn.Embedding(16, dim // 2)
        self.dur = nn.Embedding(16, dim // 2)
        self.is_rand = nn.Embedding(2, dim // 2)
        self.seq_pos = nn.Embedding(seq_len, dim)
        for e in (self.item, self.user):
            nn.init.normal_(e.weight, std=0.02)
            with torch.no_grad():
                e.weight[0].zero_()

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.user(batch["user"])
        i = self.item(batch["item"])
        ctx = [self.hour(batch["hour"]), self.tab(batch["tab"]), self.play(batch["play"]),
               self.dur(batch["dur"]), self.is_rand(batch["is_rand"])]
        ctx_emb = torch.cat(ctx, dim=-1)
        seq = self.item(batch["seq"]) + self.seq_pos.weight.unsqueeze(0)
        return u, i, ctx_emb, seq


class AttentionUnit(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim * 4, dim), nn.PReLU(), nn.Linear(dim, 1))

    def forward(self, target: torch.Tensor, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        t = target.unsqueeze(1).expand_as(seq)
        x = torch.cat([t, seq, t - seq, t * seq], dim=-1)
        score = self.fc(x).squeeze(-1).masked_fill(mask == 0, -1e9)
        w = torch.softmax(score, dim=-1).unsqueeze(-1)
        return (w * seq).sum(dim=1)


class DIN(nn.Module):
    def __init__(self, item_vocab: int, user_vocab: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.emb_dim
        self.bank = EmbeddingBank(item_vocab, user_vocab, d, cfg.seq_len)
        self.att = AttentionUnit(d)
        in_dim = d * 3 + d // 2 * 5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden[0]), nn.PReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden[0], cfg.hidden[1]), nn.PReLU(),
            nn.Linear(cfg.hidden[1], 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        u, i, ctx, seq = self.bank(batch)
        mask = (batch["seq"] != 0).float()
        interest = self.att(i, seq, mask)
        x = torch.cat([u, i, interest, ctx], dim=-1)
        return self.mlp(x).squeeze(-1)


class CrossNetV2(nn.Module):
    def __init__(self, dim: int, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class DCNv2(nn.Module):
    def __init__(self, item_vocab: int, user_vocab: int, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.emb_dim
        self.bank = EmbeddingBank(item_vocab, user_vocab, d, cfg.seq_len)
        in_dim = d * 3 + d // 2 * 5
        self.cross = CrossNetV2(in_dim, cfg.cross_layers)
        self.deep = nn.Sequential(nn.Linear(in_dim, cfg.hidden[0]), nn.PReLU(), nn.Dropout(cfg.dropout),
                                  nn.Linear(cfg.hidden[0], cfg.hidden[1]), nn.PReLU())
        self.head = nn.Linear(in_dim + cfg.hidden[1], 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        u, i, ctx, seq = self.bank(batch)
        mask = (batch["seq"] != 0).float().unsqueeze(-1)
        seq_sum = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        x0 = torch.cat([u, i, seq_sum, ctx], dim=-1)
        cross = self.cross(x0)
        deep = self.deep(x0)
        return self.head(torch.cat([cross, deep], dim=-1)).squeeze(-1)


def build_model(model_type: str, item_vocab: int, user_vocab: int,
                cfg: ModelConfig | None = None) -> nn.Module:
    cfg = cfg or ModelConfig(model_type=model_type)
    if model_type == "din":
        return DIN(item_vocab, user_vocab, cfg)
    if model_type == "dcnv2":
        return DCNv2(item_vocab, user_vocab, cfg)
    raise ValueError(f"unknown model_type {model_type}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
