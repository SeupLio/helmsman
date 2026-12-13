#!/usr/bin/env python
"""阶段门自动检查器（与计划书提供的一致；复制到 scripts/gate.py）。"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import operator
import pathlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
GATES = ROOT / "gates"
OUT = ROOT / "reports" / "gates"
TMP = ROOT / ".gate"
OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt, "==": operator.eq}
PROV_FIELDS = ("git_commit", "seed", "config_hash", "created_at", "command")
ASSERT_RE = r"assert |pytest\.raises|self\.assert"


@dataclass
class Result:
    gate: str
    cid: str
    desc: str
    level: str
    hard: bool
    ok: bool
    detail: str
    seconds: float


def sh(cmd: str, timeout: int = 1800) -> tuple[int, str, float]:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-4000:], time.time() - t0
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s", time.time() - t0


def dig(obj, dotted: str):
    for k in dotted.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def load_json(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def c_cmd(c: dict) -> tuple[bool, str]:
    code, out, _ = sh(c["run"], c.get("timeout", 1800))
    return code == 0, f"exit={code}\n{out[-1500:]}"


def c_file(c: dict) -> tuple[bool, str]:
    p = ROOT / c["path"]
    if not p.exists():
        return False, f"{c['path']} 不存在"
    size = p.stat().st_size
    return size >= c.get("min_bytes", 1), f"{c['path']}: {size} bytes"


def c_pytest(c: dict) -> tuple[bool, str]:
    TMP.mkdir(exist_ok=True)
    xml = TMP / f"junit_{c['id']}.xml"
    xml.unlink(missing_ok=True)
    cov = ""
    if c.get("cov_package"):
        cov = f" --cov={c['cov_package']} --cov-report=json:{TMP / ('cov_' + c['id'] + '.json')}"
    code, out, _ = sh(f"pytest {c['args']} -q --junitxml={xml}{cov}", c.get("timeout", 3600))
    if not xml.exists():
        return False, f"pytest 没有生成结果文件（exit={code}）\n{out[-1500:]}"
    root = ET.parse(xml).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    n = sum(int(s.get("tests", 0)) for s in suites)
    failed = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    skipped = sum(int(s.get("skipped", 0)) for s in suites)
    problems = []
    if failed:
        problems.append(f"{failed} 个失败")
    if n < c.get("min_tests", 1):
        problems.append(f"测试数 {n} < 要求的 {c.get('min_tests', 1)}")
    if skipped > c.get("max_skipped", 0):
        problems.append(f"跳过 {skipped} > 允许的 {c.get('max_skipped', 0)}")
    detail = f"tests={n} failed={failed} skipped={skipped}"
    if c.get("cov_package"):
        pct = json.loads((TMP / f"cov_{c['id']}.json").read_text())["totals"]["percent_covered"]
        detail += f" coverage={pct:.1f}%"
        if pct < c.get("min_cov", 0):
            problems.append(f"覆盖率 {pct:.1f}% < {c['min_cov']}%")
    if problems:
        detail += "；" + "；".join(problems) + f"\n{out[-1500:]}"
    return not problems, detail


def c_metric(c: dict) -> tuple[bool, str]:
    try:
        v = dig(load_json(c["file"]), c["key"])
    except Exception as e:  # noqa: BLE001
        return False, f"无法读取 {c['file']} 的 {c['key']}（{e}）"
    ok = OPS[c["op"]](float(v), float(c["value"]))
    return ok, f"{c['key']} = {v}（要求 {c['op']} {c['value']}）"


def c_provenance(c: dict) -> tuple[bool, str]:
    files = sorted(ROOT.glob(c["glob"]))
    if not files:
        return False, f"没有匹配 {c['glob']} 的结果文件"
    bad = []
    for path in files:
        try:
            prov = json.loads(path.read_text(encoding="utf-8")).get("provenance", {})
        except json.JSONDecodeError:
            bad.append(f"{path.relative_to(ROOT)} 不是合法 JSON")
            continue
        miss = [k for k in c.get("require", PROV_FIELDS) if k not in prov]
        if miss:
            bad.append(f"{path.relative_to(ROOT)} 缺少 {miss}")
            continue
        code, _, _ = sh(f"git merge-base --is-ancestor {prov['git_commit']} HEAD", 30)
        if code != 0:
            bad.append(f"{path.relative_to(ROOT)} 的 commit {prov['git_commit'][:8]} 不在当前历史中")
    return not bad, f"{len(files)} 个结果文件" + ("；" + "；".join(bad[:10]) if bad else "，溯源字段齐全")


def c_grep_absent(c: dict) -> tuple[bool, str]:
    pat = re.compile(c["pattern"])
    hits = []
    for g in c["paths"]:
        for p in ROOT.glob(g):
            if p.is_file():
                for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if pat.search(line):
                        hits.append(f"{p.relative_to(ROOT)}:{i}")
    allow = c.get("allow", 0)
    return len(hits) <= allow, f"{len(hits)} 处匹配（允许 {allow}）" + ("\n" + "\n".join(hits[:20]) if hits else "")


def _git_count(pattern: str, ref: str | None, paths: list[str]) -> int:
    refpart = f" {ref}" if ref else ""
    _, out, _ = sh(f"git grep -c -E \"{pattern}\"{refpart} -- {' '.join(paths)}", 60)
    total = 0
    for line in out.splitlines():
        tail = line.rsplit(":", 1)[-1]
        if tail.isdigit():
            total += int(tail)
    return total


def c_tests_not_weakened(c: dict) -> tuple[bool, str]:
    base = c["base_tag"]
    code, _, _ = sh(f"git rev-parse -q --verify refs/tags/{base}", 30)
    if code != 0:
        return True, f"基线 tag {base} 不存在（首个阶段），跳过"
    paths = c.get("paths", ["tests"])
    a0, a1 = _git_count(ASSERT_RE, base, paths), _git_count(ASSERT_RE, None, paths)
    t0, t1 = _git_count(r"def test_", base, paths), _git_count(r"def test_", None, paths)
    return a1 >= a0 and t1 >= t0, f"断言数 {a0} → {a1}，测试函数 {t0} → {t1}（未提交的测试文件不计入，请先 commit）"


def c_reproduce(c: dict) -> tuple[bool, str]:
    try:
        ref = float(dig(load_json(c["reference_file"]), c["key"]))
    except Exception as e:  # noqa: BLE001
        return False, f"读不到记录值（{e}）"
    code, out, _ = sh(c["run"], c.get("timeout", 1800))
    if code != 0:
        return False, f"复现命令失败 exit={code}\n{out[-800:]}"
    new = float(dig(load_json(c["result_file"]), c["key"]))
    rel = abs(new - ref) / max(abs(ref), 1e-9)
    tol = c.get("rel_tol", 0.1)
    return rel <= tol, f"记录值 {ref:.4g}，复现值 {new:.4g}，相对差 {rel:.1%}（允许 {tol:.0%}）"


CHECKS = {"cmd": c_cmd, "file": c_file, "pytest": c_pytest, "metric": c_metric, "provenance": c_provenance,
          "grep_absent": c_grep_absent, "tests_not_weakened": c_tests_not_weakened, "reproduce": c_reproduce}


def load_gate(gid: str) -> dict:
    return yaml.safe_load((GATES / f"{gid}.yaml").read_text(encoding="utf-8"))


def run_gate(gid: str, level: str, only_hard: bool = False) -> tuple[list[Result], list[str]]:
    g = load_gate(gid)
    results = []
    for c in g.get("checks", []):
        lv, hard = c.get("level", "l1"), c.get("hard", True)
        if level != "all" and lv != level:
            continue
        if only_hard and not hard:
            continue
        if c["type"] == "tests_not_weakened":
            c.setdefault("base_tag", g.get("base_tag", ""))
        t0 = time.time()
        try:
            ok, detail = CHECKS[c["type"]](c)
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"检查器异常：{e!r}"
        results.append(Result(gid, c["id"], c.get("desc", ""), lv, hard, ok, detail, time.time() - t0))
        print(f"[{gid}] {'PASS' if ok else 'FAIL'} {c['id']} ({time.time() - t0:.0f}s)", flush=True)
    return results, g.get("manual", [])


def write_report(gid: str, title: str, level: str, current: list[Result], regression: list[Result],
                 manual: list[str]) -> pathlib.Path:
    OUT.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M")
    _, head, _ = sh("git rev-parse --short HEAD", 10)
    hard_fail = [r for r in current + regression if r.hard and not r.ok]
    soft_fail = [r for r in current if not r.hard and not r.ok]
    lines = [f"# 阶段门报告：{gid} {title}", "",
             f"- 时间：{ts}　commit：{head.strip()}　层级：{level}",
             f"- 结论：**{'自动检查通过，等待人工验收' if not hard_fail else '存在硬门槛失败'}**",
             f"- 硬门槛失败 {len(hard_fail)} 项；报告项未达标 {len(soft_fail)} 项；回归检查 {len(regression)} 项", "",
             "## 本阶段检查", "", "| 检查 | 说明 | 层级 | 硬门槛 | 结果 | 摘要 |", "|---|---|---|---|---|---|"]
    for r in current:
        summary = r.detail.splitlines()[0][:120] if r.detail else ""
        lines.append(f"| {r.cid} | {r.desc} | {r.level} | {'是' if r.hard else '否'} | "
                     f"{'✅' if r.ok else '❌'} | {summary} |")
    if regression:
        lines += ["", "## 回归检查（之前阶段的 L1 硬门槛）", ""]
        bad = [r for r in regression if not r.ok]
        lines.append(f"共 {len(regression)} 项，失败 {len(bad)} 项。")
        lines += [f"- ❌ {r.gate}/{r.cid}：{r.detail.splitlines()[0][:160]}" for r in bad]
    lines += ["", "## 人工验收清单（由你勾选）", ""] + [f"- [ ] {m}" for m in manual]
    lines += ["", "## 失败详情", ""]
    for r in [x for x in current + regression if not x.ok]:
        lines += [f"<details><summary>{r.gate}/{r.cid}</summary>", "", "```", r.detail, "```", "</details>", ""]
    lines += ["", "---", f"人工验收通过后：`git tag gate/{gid} && git push --tags`，并在 docs/gate_signoff.md 记录。"]
    path = OUT / f"{gid}_{ts}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate")
    ap.add_argument("--level", default="all", choices=["l1", "l2", "all"])
    ap.add_argument("--no-regression", action="store_true")
    a = ap.parse_args()
    order = [x.strip() for x in (GATES / "order.txt").read_text().splitlines() if x.strip()]
    if a.gate not in order:
        sys.exit(f"{a.gate} 不在 gates/order.txt 中")
    regression: list[Result] = []
    if not a.no_regression:
        for prev in order[: order.index(a.gate)]:
            if (GATES / f"{prev}.yaml").exists():
                regression += run_gate(prev, "l1", only_hard=True)[0]
    current, manual = run_gate(a.gate, a.level)
    path = write_report(a.gate, load_gate(a.gate).get("title", ""), a.level, current, regression, manual)
    print(f"\n报告：{path.relative_to(ROOT)}")
    sys.exit(1 if any(r.hard and not r.ok for r in current + regression) else 0)


if __name__ == "__main__":
    main()
