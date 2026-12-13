"""AutoResearch 实验 Harness：白名单、冒烟拦截、GPU 预算、实验血缘、测试集隔离。

安全边界（面试要讲清楚）：
- 白名单：Agent 只能改 `configs/recsys/*.yaml`、`recsys/features.py`、`recsys/model.py`；
  其它文件（数据加载、指标、训练循环）改动会被拒绝。
- 冒烟拦截：每次提交先 py_compile + 1% 数据单 epoch 冒烟；坏补丁在冒烟阶段被拦下，不计入 GPU 预算。
- 预算：按实测 GPU 分钟累计，超预算立即停止（进程级强杀 + 记账）。
- 测试集隔离：训练进程不加载 test 分片；只有 `--eval-test`（人工 final-eval）能读。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[4]
RECSYS = ROOT / "src" / "helmsman" / "apps" / "autoresearch" / "recsys"
WHITELIST = {
    "configs": ["configs/recsys/din.yaml", "configs/recsys/dcnv2.yaml", "configs/recsys/agent.yaml"],
    "code": ["model.py", "features.py"],
}


class BudgetExceeded(RuntimeError):
    pass


class RejectedPatch(RuntimeError):
    pass


@dataclass
class ExperimentRecord:
    exp_id: str
    kind: str                    # baseline | agent | optuna | random | final
    config_path: str
    seed: int
    status: str                  # ok | smoke_failed | budget_exceeded | error
    val_gauc: float | None = None
    val_auc: float | None = None
    test_gauc: float | None = None
    gpu_minutes: float = 0.0
    smoke: bool = False
    patch: str = ""
    config_hash: str = ""
    data_hash: str = ""
    error: str = ""
    at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class ExperimentHarness:
    def __init__(self, data_path: str, budget_gpu_minutes: float = 60.0,
                 workdir: str | pathlib.Path = "runs/autoresearch",
                 lineage_path: str | pathlib.Path = "experiments/E10/lineage.jsonl",
                 python: str | None = None) -> None:
        self.data_path = data_path
        self.budget = budget_gpu_minutes
        self.workdir = pathlib.Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = pathlib.Path(lineage_path)
        self.lineage_path.parent.mkdir(parents=True, exist_ok=True)
        self.python = python or sys.executable
        self.used_minutes = 0.0
        self.n_experiments = 0
        self.n_smoke_failed = 0
        self.data_hash = self._hash_file(data_path)[:16] if pathlib.Path(data_path).exists() else "missing"

    @staticmethod
    def _hash_file(path: str | pathlib.Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # ---------------- 工作区与补丁 ----------------
    def _sandbox(self, exp_id: str) -> pathlib.Path:
        d = self.workdir / exp_id
        if d.exists():
            shutil.rmtree(d)
        (d / "src" / "helmsman" / "apps" / "autoresearch" / "recsys").mkdir(parents=True)
        (d / "configs" / "recsys").mkdir(parents=True, exist_ok=True)
        dest = d / "src" / "helmsman" / "apps" / "autoresearch" / "recsys"
        for name in ("data.py", "metrics.py", "train.py", "features.py", "model.py", "__init__.py"):
            shutil.copy2(RECSYS / name, dest / name)
        for cfg in (ROOT / "configs" / "recsys").glob("*.yaml"):
            shutil.copy2(cfg, d / "configs" / "recsys" / cfg.name)
        # 让复制出来的包可被 import：顶层包结构
        for pkg in (d / "src" / "helmsman", d / "src" / "helmsman" / "apps",
                    d / "src" / "helmsman" / "apps" / "autoresearch"):
            (pkg / "__init__.py").touch()
        return d

    @staticmethod
    def _allowed(rel: str) -> bool:
        return rel in WHITELIST["configs"] or (rel.startswith("configs/recsys/") and rel.endswith(".yaml")) \
            or any(rel.endswith(f"recsys/{c}") for c in WHITELIST["code"])

    def apply_patch(self, sandbox: pathlib.Path, patch: dict[str, str]) -> str:
        """patch: {相对路径: 新内容}；只允许白名单文件。返回 unified diff。"""
        diff_parts = []
        for rel, content in patch.items():
            rel_norm = rel.replace("\\", "/")
            if not self._allowed(rel_norm):
                raise RejectedPatch(f"修改了白名单之外的文件：{rel_norm}")
            target = sandbox / rel_norm if rel_norm.startswith("configs/") else \
                sandbox / "src" / "helmsman" / "apps" / "autoresearch" / "recsys" / pathlib.Path(rel_norm).name
            old = target.read_text(encoding="utf-8") if target.exists() else ""
            diff_parts.append("".join(difflib.unified_diff(
                old.splitlines(True), content.splitlines(True), fromfile=str(rel_norm), tofile=str(rel_norm))))
            target.write_text(content, encoding="utf-8")
        return "".join(diff_parts)

    # ---------------- 运行 ----------------
    def _env(self, sandbox: pathlib.Path) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{sandbox / 'src'}{os.pathsep}{ROOT / 'src'}"
        env["HELM_NO_TEST"] = "1"
        env.setdefault("TMPDIR", str(self.workdir / "tmp"))
        return env

    def run(self, kind: str, config_path: str, seed: int = 0, patch: dict[str, str] | None = None,
            max_gpu_minutes: float | None = None, smoke_only: bool = False) -> ExperimentRecord:
        if self.used_minutes >= self.budget:
            raise BudgetExceeded(f"预算已用尽：{self.used_minutes:.1f}/{self.budget:.1f} GPU 分钟")
        exp_id = f"{kind}_{self.n_experiments:03d}_{uuid.uuid4().hex[:4]}"
        self.n_experiments += 1
        sandbox = self._sandbox(exp_id)
        rec = ExperimentRecord(exp_id=exp_id, kind=kind, config_path=config_path, seed=seed,
                               status="ok", data_hash=self.data_hash,
                               at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        try:
            if patch:
                rec.patch = self.apply_patch(sandbox, patch)
            # 静态检查
            for py in (sandbox / "src" / "helmsman" / "apps" / "autoresearch" / "recsys").glob("*.py"):
                p = subprocess.run([self.python, "-m", "py_compile", str(py)], capture_output=True, text=True)
                if p.returncode != 0:
                    rec.status = "smoke_failed"
                    rec.error = f"静态检查失败：{p.stderr[-500:]}"
                    self.n_smoke_failed += 1
                    self._log(rec)
                    return rec
            cfg_abs = sandbox / config_path if not pathlib.Path(config_path).is_absolute() else \
                pathlib.Path(config_path)
            rec.config_hash = self._hash_file(cfg_abs)[:16]
            # 冒烟
            smoke = self._run_train(sandbox, cfg_abs, seed, self.workdir / exp_id / "smoke.json", smoke=True,
                                    max_minutes=3)
            if smoke["returncode"] != 0:
                rec.status = "smoke_failed"
                rec.error = f"冒烟失败：{smoke['stderr'][-800:]}"
                rec.smoke = True
                self.n_smoke_failed += 1
                self._log(rec)
                return rec
            rec.smoke = True
            if smoke_only:
                self._log(rec)
                return rec
            # 正式训练
            minutes = max_gpu_minutes or max(2.0, self.budget - self.used_minutes)
            out = self.workdir / exp_id / "result.json"
            res = self._run_train(sandbox, cfg_abs, seed, out, smoke=False, max_minutes=minutes)
            self.used_minutes += res["gpu_minutes"]
            rec.gpu_minutes = res["gpu_minutes"]
            if res["returncode"] != 0:
                rec.status = "budget_exceeded" if res["returncode"] == 124 else "error"
                rec.error = res["stderr"][-800:]
                self._log(rec)
                return rec
            data = json.loads(out.read_text(encoding="utf-8"))
            rec.val_gauc = data["val"]["gauc"]
            rec.val_auc = data["val"]["auc"]
            rec.test_gauc = (data.get("test") or {}).get("gauc")
            rec.extra = {"params": data.get("params"), "best_epoch": data.get("best_epoch")}
        except (RejectedPatch, BudgetExceeded) as e:
            rec.status = "error"
            rec.error = str(e)
        finally:
            self._log(rec)
        return rec

    def _run_train(self, sandbox: pathlib.Path, cfg: pathlib.Path, seed: int, out: pathlib.Path,
                   smoke: bool, max_minutes: float) -> dict[str, Any]:
        cmd = [self.python, "-m", "helmsman.apps.autoresearch.recsys.train",
               "--data", self.data_path, "--config", str(cfg), "--seed", str(seed),
               "--out", str(out), "--max-gpu-minutes", str(max_minutes)]
        if smoke:
            cmd.append("--smoke")
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=self._env(sandbox),
                               timeout=(max_minutes * 60 * 1.5 + 300))
            rc, err = p.returncode, p.stderr
        except subprocess.TimeoutExpired:
            rc, err = 124, f"超时（预算 {max_minutes} 分钟）"
        return {"returncode": rc, "stderr": err, "gpu_minutes": round((time.time() - t0) / 60, 2)}

    def _log(self, rec: ExperimentRecord) -> None:
        with self.lineage_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        return {"used_gpu_minutes": round(self.used_minutes, 2), "budget": self.budget,
                "experiments": self.n_experiments, "smoke_failed": self.n_smoke_failed,
                "remaining": round(self.budget - self.used_minutes, 2)}
