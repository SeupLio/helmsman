"""在飞轮产出的成功轨迹上做 LoRA SFT（E11 的训练段）。

数据：`experiments/E11/sft.jsonl`（build_flywheel.py 产出，只含检查器判定成功的轨迹）。
做法：
- 用模型自己的 chat template 渲染对话；工具定义与线上一致（ShopSim 的 15 个工具）；
- 只对 assistant turn 计算 loss（prompt / tool 输出全部 mask 成 -100）；
- LoRA 微调（r=8，全线性层），bf16，梯度累积；训练日志写 JSON，便于报告 loss 曲线。

不做的事：不合并权重（推理时用 peft 加载 adapter），不跑 DPO/GRPO。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
import tempfile
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.envs.shopsim.db import ShopDB  # noqa: E402
from helmsman.envs.shopsim.tools import build_tools  # noqa: E402
from helmsman.tools.registry import ToolRegistry  # noqa: E402

MAX_LEN = 3072


def build_examples(rows: list[dict[str, Any]], tok: Any, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for r in rows:
        msgs = r["messages"]
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            try:
                prefix = tok.apply_chat_template(msgs[:i], tools=tools, tokenize=False,
                                                 add_generation_prompt=True)
                full = tok.apply_chat_template(msgs[:i + 1], tools=tools, tokenize=False,
                                               add_generation_prompt=False)
            except Exception:  # noqa: BLE001  # 个别轨迹的 tool_call_id 对不上就跳过
                continue
            if not full.startswith(prefix):
                continue
            target = full[len(prefix):]
            p_ids = tok(prefix, add_special_tokens=False).input_ids
            t_ids = tok(target, add_special_tokens=False).input_ids
            if not t_ids or len(p_ids) + len(t_ids) > MAX_LEN:
                continue
            examples.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids,
                             "task_id": r.get("task_id")})
    return examples


def pad_batch(batch: list[dict[str, Any]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mx = max(len(b["input_ids"]) for b in batch)
    ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (mx - n))
        labels.append(b["labels"] + [-100] * (mx - n))
        attn.append([1] * n + [0] * (mx - n))
    return (torch.tensor(ids, dtype=torch.long, device="cuda"),
            torch.tensor(labels, dtype=torch.long, device="cuda"),
            torch.tensor(attn, dtype=torch.long, device="cuda"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="experiments/E11/sft.jsonl")
    ap.add_argument("--base-model", default="/mnt/data_disk_2/lipeishuo/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="/mnt/data_disk_2/lipeishuo/models/Qwen2.5-1.5B-ShopSim-LoRA")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    rows = [json.loads(line) for line in pathlib.Path(a.data).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise SystemExit(f"{a.data} 为空：先跑 build_flywheel.py 且至少要有成功轨迹")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True)
    tmp = tempfile.mkdtemp(prefix="sft_tools_")
    registry = ToolRegistry(build_tools(ShopDB(pathlib.Path(tmp) / "t.db")))
    tools = registry.openai_specs()
    examples = build_examples(rows, tok, tools)
    if a.max_examples:
        examples = examples[: a.max_examples]
    if not examples:
        raise SystemExit("没有可训练的 assistant turn（检查 sft.jsonl 的 messages 结构）")
    print(f"轨迹 {len(rows)} 条 → 训练样本 {len(examples)} 个", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True).to("cuda")
    model.config.use_cache = False
    lconf = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lconf)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    rng = random.Random(a.seed)
    step, t0, losses = 0, time.perf_counter(), []
    for epoch in range(a.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        accum = 0
        opt.zero_grad()
        for k in range(0, len(order), a.batch_size):
            batch = [examples[i] for i in order[k: k + a.batch_size]]
            ids, labels, attn = pad_batch(batch, tok.pad_token_id or tok.eos_token_id)
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            (out.loss / a.grad_accum).backward()
            accum += 1
            if accum == a.grad_accum:
                opt.step()
                opt.zero_grad()
                step += 1
                losses.append({"step": step, "epoch": epoch, "loss": round(float(out.loss.item()), 4)})
                if step % 5 == 0:
                    print(f"epoch {epoch} step {step} loss {out.loss.item():.4f}", flush=True)
                accum = 0
        if accum:                        # 最后一个不满的累积窗口
            opt.step()
            opt.zero_grad()

    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    log = {"n_traces": len(rows), "n_examples": len(examples), "epochs": a.epochs,
           "lr": a.lr, "batch_size": a.batch_size, "grad_accum": a.grad_accum,
           "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "wall_clock_s": round(time.perf_counter() - t0, 1), "losses": losses,
           "loss_first": losses[0]["loss"] if losses else None,
           "loss_last": losses[-1]["loss"] if losses else None,
           "data": str(a.data), "base_model": a.base_model}
    (out_dir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "losses"}, ensure_ascii=False, indent=2))
    print("adapter 写入", out_dir)


if __name__ == "__main__":
    main()
