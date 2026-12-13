"""训练入口：DIN / DCN-v2，按时间切分评估 GAUC/AUC/LogLoss，可限制 GPU 预算。

用法：
  python -m helmsman.apps.autoresearch.recsys.train --data data/kuairand.npz \
      --config configs/recsys/din.yaml --seed 0 --out runs/recsys/din_s0.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import RecsysData, load_npz
from .features import FeatureConfig, check_leakage
from .metrics import evaluate_all
from .model import ModelConfig, build_model, count_params

KEYS = ("user", "item", "seq", "seq_len", "hour", "tab", "is_rand", "play", "dur", "label")


class ArrayDataset(Dataset):  # type: ignore[type-arg]
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = {k: arrays[k] for k in KEYS}

    def __len__(self) -> int:
        return len(self.arrays["label"])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.asarray(self.arrays[k][i], dtype=np.int64)) for k in KEYS}


def make_loader(arrays: dict[str, np.ndarray], batch_size: int, shuffle: bool,
                num_workers: int = 4) -> DataLoader:  # type: ignore[type-arg]
    return DataLoader(ArrayDataset(arrays), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True, drop_last=False,
                      persistent_workers=num_workers > 0)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, labels, users = [], [], []
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits = model(b)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(b["label"].cpu().numpy())
        users.append(b["user"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(users)


def train_one(data: RecsysData, cfg: ModelConfig, seed: int, device: torch.device,
              max_gpu_minutes: float = 30.0, eval_test: bool = False,
              log: Any = None) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg.model_type, data.item_vocab_size, data.user_vocab_size, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_loader = make_loader(data.train, cfg.batch_size, True, cfg.num_workers)
    val_loader = make_loader(data.val, cfg.batch_size, False, cfg.num_workers)
    best_gauc, best_state, best_epoch = -1.0, None, -1
    history = []
    t_start = time.perf_counter()
    steps = 0
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss, n = 0.0, 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            logits = model(b)
            loss = loss_fn(logits, b["label"].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(b["label"])
            n += len(b["label"])
            steps += 1
            if steps % 200 == 0:
                used_min = (time.perf_counter() - t_start) / 60
                if used_min > max_gpu_minutes:
                    if log:
                        log(f"达到 GPU 预算 {max_gpu_minutes:.1f} 分钟，提前停止")
                    break
        val_prob, val_y, val_u = predict(model, val_loader, device)
        m = evaluate_all(val_y, val_prob, val_u)
        m["epoch"] = epoch
        m["train_loss"] = epoch_loss / max(n, 1)
        history.append(m)
        if log:
            log(f"epoch {epoch}: val GAUC={m['gauc']:.5f} AUC={m['auc']:.5f} loss={m['train_loss']:.4f}")
        if m["gauc"] > best_gauc:
            best_gauc, best_epoch = m["gauc"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        used_min = (time.perf_counter() - t_start) / 60
        if used_min > max_gpu_minutes:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    val_prob, val_y, val_u = predict(model, val_loader, device)
    val_metrics = evaluate_all(val_y, val_prob, val_u)
    out: dict[str, Any] = {"model_type": cfg.model_type, "seed": seed, "params": count_params(model),
                           "best_epoch": best_epoch, "val": val_metrics, "history": history,
                           "gpu_minutes": round((time.perf_counter() - t_start) / 60, 2),
                           "config": cfg.__dict__}
    if eval_test:
        test_loader = make_loader(data.test, cfg.batch_size, False, cfg.num_workers)
        test_prob, test_y, test_u = predict(model, test_loader, device)
        out["test"] = evaluate_all(test_y, test_prob, test_u)
    return out


def load_config(path: str | pathlib.Path) -> tuple[ModelConfig, FeatureConfig]:
    import yaml

    d = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    model_d = d.get("model", {})
    feat_d = d.get("features", {})
    cfg = ModelConfig(**{k: v for k, v in model_d.items() if k in ModelConfig.__dataclass_fields__})
    fcfg = FeatureConfig(**{k: v for k, v in feat_d.items() if k in FeatureConfig.__dataclass_fields__})
    return cfg, fcfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-gpu-minutes", type=float, default=30.0)
    ap.add_argument("--eval-test", action="store_true", help="只有人工 final-eval 才能开启")
    ap.add_argument("--smoke", action="store_true", help="1% 数据冒烟，不产出正式指标")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_npz(args.data)
    leak = check_leakage(data.meta, data)
    if not leak["ok"]:
        raise SystemExit(f"泄漏检查失败：{leak['reasons']}")
    cfg, _ = load_config(args.config)
    if args.smoke:
        n = max(1000, len(data.train["label"]) // 100)
        for part in (data.train, data.val):
            for k in part:
                part[k] = part[k][:n]
        cfg.epochs = 1
        data.meta["n_train"] = len(data.train["label"])
    result = train_one(data, cfg, args.seed, device, args.max_gpu_minutes, args.eval_test,
                       log=lambda s: print(s, flush=True))
    result["meta"] = data.meta
    result["leakage_check"] = leak
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"val_gauc": result["val"]["gauc"], "val_auc": result["val"]["auc"],
                      "test": result.get("test", {})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
