"""AutoResearch 对照实验：Agent / Optuna-TPE / 随机搜索，相同预算与搜索空间。

产物：experiments/E10/search_<method>_s<seed>.json（带 provenance），保存每轮记录与最佳配置。
测试集评估不在这里发生——由人工运行 `python scripts/final_eval.py` 触发。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helmsman.apps.autoresearch.harness import ExperimentHarness  # noqa: E402
from helmsman.apps.autoresearch.search import (best_so_far, build_agent_prompt, parse_agent_output,  # noqa: E402
                                               sample_random, to_yaml, validate)
from helmsman.llm.gateway import OpenAICompatClient, LLMRequest  # noqa: E402
from helmsman.provenance import write_result  # noqa: E402

CARDS_DIR = ROOT / "src" / "helmsman" / "apps" / "autoresearch" / "cards"


def load_cards(n: int = 12) -> list[str]:
    out = []
    for p in sorted(CARDS_DIR.glob("*.md"))[:n]:
        out.append(p.read_text(encoding="utf-8")[:400].replace("\n", " "))
    return out


def run_method(method: str, args: argparse.Namespace) -> dict:
    workdir = pathlib.Path(args.workdir) / f"{method}_s{args.seed}"
    harness = ExperimentHarness(args.data, budget_gpu_minutes=args.budget_min,
                                workdir=workdir,
                                lineage_path=args.lineage)
    rng = random.Random(args.seed)
    history: list[dict] = []
    cards = load_cards()
    client = None
    if method == "agent":
        client = OpenAICompatClient(args.base_url, args.api_key, timeout_s=120)
    sampler = None
    if method == "optuna":
        import optuna

        sampler = optuna.samplers.TPESampler(seed=args.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
    used = 0.0
    trial = 0
    while used < args.budget_min:
        t0 = time.time()
        if method == "random":
            params = sample_random(rng)
        elif method == "agent":
            import asyncio

            prompt = build_agent_prompt(history, cards)
            req = LLMRequest(model=args.model, messages=[{"role": "user", "content": prompt}],
                             params={"temperature": 0.4, "max_tokens": 400}, call_index=trial)
            resp = asyncio.run(client.complete(req))
            params = parse_agent_output(resp.content or "")
            if params is None:
                params = sample_random(rng)
        else:
            import optuna

            def objective(trial_obj: "optuna.Trial") -> float:
                from helmsman.apps.autoresearch.search import SPACE

                p = {}
                for k, choices in SPACE.items():
                    p[k] = trial_obj.suggest_categorical(k, choices)
                cfg = pathlib.Path(harness.workdir) / "configs" / f"trial_{trial_obj.number}.yaml"
                cfg.parent.mkdir(parents=True, exist_ok=True)
                cfg.write_text(to_yaml(validate(p)), encoding="utf-8")
                rec = harness.run("optuna", str(cfg), seed=args.seed, max_gpu_minutes=args.trial_minutes)
                trial_obj.set_user_attr("record", rec.to_dict())
                return rec.val_gauc or 0.0

            study.optimize(objective, n_trials=1, catch=(Exception,))
            tr = study.trials[-1]
            rec_d = tr.user_attrs.get("record", {})
            history.append({"params": tr.params, "val_gauc": rec_d.get("val_gauc")})
            used = harness.used_minutes
            trial += 1
            print(f"[optuna] trial {trial} val_gauc={rec_d.get('val_gauc')} used={used:.1f}m", flush=True)
            continue
        cfg = (pathlib.Path(harness.workdir) / "configs" / f"trial_{trial}.yaml").resolve()
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(to_yaml(params), encoding="utf-8")
        rec = harness.run(method, str(cfg), seed=args.seed, max_gpu_minutes=args.trial_minutes)
        history.append({"params": params, "val_gauc": rec.val_gauc, "status": rec.status,
                        "gpu_minutes": rec.gpu_minutes, "exp_id": rec.exp_id})
        used = harness.used_minutes
        trial += 1
        print(f"[{method}] trial {trial} {params} -> val_gauc={rec.val_gauc} status={rec.status} "
              f"used={used:.1f}m elapsed={time.time() - t0:.0f}s", flush=True)
    best = best_so_far(history)
    result = {"method": method, "seed": args.seed, "history": history, "best": best,
              "harness": harness.summary(), "wall_s": round(time.time() - t0, 1),
              "budget_minutes": args.budget_min}
    if client is not None:
        import asyncio

        asyncio.run(client.close())
    path = write_result(f"experiments/E10/search_{method}_s{args.seed}.json", result,
                        {"method": method, "seed": args.seed, "space": "search.SPACE",
                         "budget_minutes": args.budget_min, "trial_minutes": args.trial_minutes},
                        seed=args.seed, allow_dirty=True,
                        extra={"lineage": args.lineage})
    print(f"[{method}] best={best} -> {path}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["agent", "optuna", "random"])
    ap.add_argument("--data", default="/mnt/data_disk_2/lipeishuo/data/kuairand_1k.npz")
    ap.add_argument("--budget-min", type=float, default=12.0)
    ap.add_argument("--trial-minutes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workdir", default="runs/autoresearch")
    ap.add_argument("--lineage", default="experiments/E10/lineage.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="local-7b")
    args = ap.parse_args()
    run_method(args.method, args)


if __name__ == "__main__":
    main()
