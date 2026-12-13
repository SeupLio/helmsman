"""helm 命令行：run / resume / replay / fork / show / approve / ls / replay-report。

设计原则：所有命令都直接读写事件存储，不做“隐藏状态”；
show 把崩溃点（有请求无完成）与恢复点（时间跳跃）显式标出来，便于面试演示。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .config import Settings, open_store
from .context.assembler import ContextAssembler
from .core.events import Event, EventType
from .core.kernel import Kernel, KernelConfig
from .core.replay import ReplayEngine
from .core.state import fold
from .envs.demo import EffectLedger, make_tools, scripted
from .llm.gateway import LLMResponse, OpenAICompatClient, ScriptedLLM, ToolCallOut
from .tools.registry import ToolRegistry


def _load_scenario(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _script_from_spec(spec: dict[str, Any]) -> list[LLMResponse]:
    rounds = spec.get("script") or []
    calls: list[list[tuple[str, dict[str, Any]]]] = []
    for rnd in rounds:
        calls.append([(c["tool"], c.get("args") or {}) for c in rnd])
    return scripted(calls, final=spec.get("final", "完成"))


async def _run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    spec: dict[str, Any] = {}
    if args.scenario:
        spec = _load_scenario(args.scenario)
    ledger_path = Path(args.ledger or spec.get("ledger") or settings.workdir / "demo_ledger.json")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = EffectLedger(ledger_path)
    tools = ToolRegistry(make_tools(ledger, fail_on=args.fail_tool))
    cfg = KernelConfig(max_steps=args.max_steps, crash_after_seq=args.crash_after)
    if args.crash_after is not None and args.crash_exit:
        cfg.crash_mode = "exit"
    if args.llm == "scripted":
        llm: Any = ScriptedLLM(_script_from_spec(spec) if spec else scripted([]), final="完成")
    else:
        llm = OpenAICompatClient(settings.llm_base_url, settings.llm_api_key)
    kernel = Kernel(store, llm, tools, ContextAssembler(), cfg, workdir=settings.workdir)
    task = args.task or spec.get("task") or "演示任务"
    rid = await kernel.run(task, agent_name=spec.get("name", "demo"), agent_version="v0",
                           model=args.model or spec.get("model") or "scripted",
                           system_prompt=args.system or spec.get("system_prompt") or "")
    st = fold(await store.load(rid))
    print(f"run_id={rid}\nstatus={st.status}\nevents={len(await store.load(rid))} steps={st.step} "
          f"tools={st.tool_calls} tokens={st.tokens_used}")
    if st.status == "waiting_approval":
        print(f"等待人工确认：{st.approval_pending}")
    if st.failure_reason:
        print(f"失败原因：{st.failure_reason}")
    return 0


async def _resume(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    ledger = EffectLedger(args.ledger or settings.workdir / "demo_ledger.json")
    kernel = Kernel(store, ScriptedLLM([]), ToolRegistry(make_tools(ledger)), ContextAssembler(),
                   KernelConfig(max_steps=args.max_steps), workdir=settings.workdir)
    rid = uuid.UUID(args.run_id)
    await kernel.resume(rid)
    st = fold(await store.load(rid))
    print(f"run_id={rid}\nstatus={st.status}\nsteps={st.step}\ntools={st.tool_calls}")
    if st.failure_reason:
        print(f"失败原因：{st.failure_reason}")
    return 0


async def _show(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    rid = uuid.UUID(args.run_id)
    events = await store.load(rid)
    run = await store.get_run(rid)
    if run is not None:
        print(f"run {rid} agent={run.agent_name}@{run.agent_version} status={run.status}"
              + (f" parent={run.parent_run_id} fork@{run.forked_at_seq}" if run.parent_run_id else ""))
    pending_llm: dict[int, Event] = {}
    pending_tool: dict[str, Event] = {}
    last_ts = None
    for ev in events:
        ts = ev.created_at
        gap = (ts - last_ts).total_seconds() if last_ts else 0.0
        last_ts = ts
        if gap > 3:
            print(f"   ⏸  恢复点：与上一条事件相隔 {gap:.1f}s（进程曾中断）")
        summary = _summarize(ev)
        print(f"{ev.seq:>4} {ts.strftime('%H:%M:%S.%f')[:-3]} {ev.type.value:<20} {summary}")
        if ev.type == EventType.LLM_REQUESTED:
            pending_llm[ev.payload.get("call_index", -1)] = ev
        elif ev.type == EventType.LLM_COMPLETED:
            pending_llm.pop(ev.payload.get("call_index", -1), None)
        elif ev.type == EventType.TOOL_REQUESTED:
            pending_tool[ev.idem_key or f"seq{ev.seq}"] = ev
        elif ev.type in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED):
            pending_tool.pop(ev.idem_key or "", None)
    for k, ev in pending_llm.items():
        print(f"   ❌ 崩溃点：seq={ev.seq} 的 llm.requested（call={k}）没有完成事件")
    for k, ev in pending_tool.items():
        print(f"   ❌ 崩溃点：seq={ev.seq} 的 tool.requested（{ev.payload.get('name')}）没有完成事件")
    return 0


def _summarize(ev: Event) -> str:
    p = ev.payload
    t = ev.type
    if t == EventType.RUN_STARTED:
        return f"task={p.get('task', '')[:40]!r} model={p.get('model')}"
    if t == EventType.STEP_STARTED:
        return f"step={p.get('step')}"
    if t == EventType.LLM_REQUESTED:
        return f"call={p.get('call_index')} ctx_tokens={p.get('context_tokens')} fp={p.get('prefix_fingerprint')}"
    if t == EventType.LLM_COMPLETED:
        r = p.get("response") or {}
        n = len(r.get("tool_calls") or [])
        return f"call={p.get('call_index')} tool_calls={n} usage={p.get('usage')}"
    if t == EventType.TOOL_REQUESTED:
        return f"{p.get('name')}({json.dumps(p.get('args'), ensure_ascii=False)[:40]}) side={p.get('side_effect')}"
    if t in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED):
        return f"{'ok' if t == EventType.TOOL_COMPLETED else 'fail'} {str(p.get('content') or p.get('error'))[:60]}"
    if t == EventType.APPROVAL_REQUESTED:
        return f"{p.get('name')} 需要人工确认"
    if t in (EventType.RUN_COMPLETED, EventType.RUN_FAILED, EventType.RUN_UNCERTAIN):
        return str(p.get("final") or p.get("reason"))[:80]
    if t == EventType.CONTEXT_COMPACTED:
        return f"{p.get('strategy')} {p.get('before_tokens')}→{p.get('after_tokens')}"
    return json.dumps(p, ensure_ascii=False)[:80]


async def _replay(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    tools = ToolRegistry(make_tools(EffectLedger(settings.workdir / "demo_ledger.json")))
    engine = ReplayEngine(store, ContextAssembler(), tools.openai_specs(),
                          prompt_override=args.override_prompt, model_override=args.override_model,
                          override_from_step=args.from_step)
    report = await engine.replay(uuid.UUID(args.run_id))
    print(report.summary())
    if args.timeline:
        for row in report.timeline:
            print(json.dumps(row, ensure_ascii=False))
    return 0 if report.ok else 2


async def _fork(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    ledger = EffectLedger(args.ledger or settings.workdir / "demo_ledger.json")
    overrides: dict[str, Any] = {}
    if args.system_prompt:
        overrides["system_prompt"] = args.system_prompt
    if args.model:
        overrides["model"] = args.model
    new_id = await store.fork(uuid.UUID(args.run_id), args.at_seq, agent_version=args.version,
                              overrides=overrides or None)
    # 子 run 以 live 模式继续；脚本可覆盖
    llm: Any
    if args.script:
        llm = ScriptedLLM(_script_from_spec(_load_scenario(args.script)))
    else:
        llm = ScriptedLLM([], final="（分叉后无脚本，直接结束）")
    kernel = Kernel(store, llm, ToolRegistry(make_tools(ledger)), ContextAssembler(),
                    KernelConfig(max_steps=args.max_steps), workdir=settings.workdir)
    await kernel.resume(new_id)
    st = fold(await store.load(new_id))
    print(f"forked_run_id={new_id}\nparent={args.run_id} at_seq={args.at_seq}\nstatus={st.status}")
    return 0


async def _approve(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    ledger = EffectLedger(args.ledger or settings.workdir / "demo_ledger.json")
    kernel = Kernel(store, ScriptedLLM([]), ToolRegistry(make_tools(ledger)), ContextAssembler(),
                    KernelConfig(), workdir=settings.workdir)
    rid = uuid.UUID(args.run_id)
    key = await kernel.approve(rid, granted=not args.deny, note=args.note)
    if key is None:
        print("该 run 没有待确认的操作")
        return 1
    print(f"已{'批准' if not args.deny else '拒绝'} {key[:12]}；运行 helm resume {rid} 继续")
    return 0


async def _ls(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    for r in await store.list_runs(args.limit):
        print(f"{r.run_id}  {r.agent_name:<12} {r.agent_version:<8} {r.status:<10} "
              f"{r.created_at.strftime('%m-%d %H:%M') if r.created_at else ''}"
              + (f"  ← fork of {r.parent_run_id}@{r.forked_at_seq}" if r.parent_run_id else ""))
    return 0


async def _stats(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = await open_store(settings)
    runs = await store.list_runs(100)
    by_status: dict[str, int] = {}
    for r in runs:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    print(json.dumps({"runs": len(runs), "by_status": by_status}, ensure_ascii=False, indent=2))
    return 0


async def _shopsim(args: argparse.Namespace) -> int:
    """跑一个 ShopSim 任务并输出检查器结果（可用于手工演示与失败轨迹收集）。"""
    from .core.kernel import Kernel, KernelConfig
    from .envs.shopsim.env import ShopSimEnv
    from .envs.shopsim.tasks import load_task

    settings = Settings.from_env()
    task = load_task(args.task_id)
    env = ShopSimEnv(task)
    workdir = settings.workdir / "shopsim"
    workdir.mkdir(parents=True, exist_ok=True)
    store = await open_store(settings)
    llm = OpenAICompatClient(args.base_url or settings.llm_base_url, args.api_key, timeout_s=args.timeout)
    kernel = Kernel(store, llm, env.registry, ContextAssembler(),
                    KernelConfig(max_steps=args.max_steps, budget_tokens=args.budget_tokens),
                    workdir=workdir)
    rid = await kernel.run(env.observation, agent_name="shopsim-cs", agent_version="v0",
                           model=args.model, system_prompt=env.system_prompt)
    approvals = 0
    while approvals < 3:
        st = fold(await store.load(rid))
        if st.status != "waiting_approval":
            break
        await kernel.approve(rid, granted=True, note="人工演示自动批准")
        await kernel.resume(rid)
        approvals += 1
    await llm.close()
    st = fold(await store.load(rid))
    out = env.evaluate()
    print(f"run_id={rid} status={st.status} success={out.success} steps={st.step} "
          f"tokens={st.tokens_used} cost={st.cost_usd:.6f}")
    if not out.success:
        print(f"failed_checks={json.dumps(out.detail['failed'], ensure_ascii=False)}")
    print(f"数据库快照：{env.db_path}（可用 helm show 查看轨迹）")
    env.close()
    return 0 if out.success else 2


async def _skills_ci(args: argparse.Namespace) -> int:
    from .skills.registry import build_known_tools, ci_check_skill

    path = Path(args.skill)
    if path.is_dir():
        path = path / "SKILL.md"
    out = ci_check_skill(path, known_tools=build_known_tools(), run_regression=not args.no_regression)
    print(json.dumps(out["details"], ensure_ascii=False, indent=2))
    if out["ok"]:
        print("准出通过")
        return 0
    print("准出被拒绝：")
    for r in out["reasons"]:
        print(" -", r)
    return 1


async def _release(args: argparse.Namespace) -> int:
    """保留集唯一入口：写访问日志 → 授权跑 holdout 评测。"""
    from .evolve.splits import ReleaseRunner

    root = Path(__file__).resolve().parents[2]
    holdout = root / "src" / "helmsman" / "envs" / "shopsim" / "tasks" / "holdout.jsonl"
    runner = ReleaseRunner(holdout, Path(args.log), max_reads=args.max_reads)
    rows = runner.load_holdout(args.purpose, args.variants)
    print(f"保留集读取已记录（第 {runner.log.count} 次），共 {len(rows)} 个任务：{args.purpose}")
    if args.eval:
        import subprocess

        env = dict(os.environ)
        env["HELM_RELEASE_TOKEN"] = f"release-{runner.log.count}"
        cmd = [sys.executable, str(root / "scripts" / "run_shopsim_eval.py"), "--split", "holdout",
               "--repeat", str(args.repeat), "--base-url", args.base_url, "--model", args.model,
               "--out", args.out, "--raw-log", args.raw_log, "--allow-dirty"]
        print("执行：", " ".join(cmd))
        return subprocess.run(cmd, env=env, cwd=root).returncode
    return 0


async def _label(args: argparse.Namespace) -> int:
    """交互式人工标注：逐条展示失败摘要，选择类别与首错步；可中断续标。"""
    from .obs.attribution import CATEGORIES, CATEGORY_ZH, LabelStore

    store = LabelStore(args.store)
    done = store.load()
    rows = [json.loads(line) for line in Path(args.results).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    todo = [r for r in rows if not r.get("success", True) and r.get("run_id") not in done]
    print(f"待标注 {len(todo)} 条（已完成 {len(done)} 条）")
    for i, r in enumerate(todo):
        if args.limit and i >= args.limit:
            break
        print(f"\n[{i + 1}/{len(todo)}] task={r.get('task_id')} run={r.get('run_id')}")
        print(f"  未通过检查：{r.get('failed_checks')}")
        print(f"  失败原因：{r.get('failure_reason')}  步数={r.get('steps')}")
        for j, c in enumerate(CATEGORIES, 1):
            print(f"  {j}. {c}（{CATEGORY_ZH[c]}）")
        try:
            choice = input("选择类别编号（回车跳过，q 退出）：").strip()
        except EOFError:
            break
        if choice == "q":
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(CATEGORIES)):
            continue
        step_raw = input("首错步（回车=未知）：").strip()
        step = int(step_raw) if step_raw.isdigit() else None
        note = input("备注（可选）：").strip()
        store.add(str(r["run_id"]), CATEGORIES[int(choice) - 1], step, note=note)
        print("已记录")
    print(f"标注文件：{store.path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="helm", description="Helmsman Agent 运行时 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="启动一次运行（scripted 演示或真实模型）")
    r.add_argument("scenario", nargs="?", help="场景 yaml 路径")
    r.add_argument("--task", default=None)
    r.add_argument("--llm", default="scripted", choices=["scripted", "local", "api"])
    r.add_argument("--model", default=None)
    r.add_argument("--system", default=None)
    r.add_argument("--ledger", default=None)
    r.add_argument("--max-steps", type=int, default=30)
    r.add_argument("--crash-after", type=int, default=None, help="在第 N 个事件后注入崩溃（演示用）")
    r.add_argument("--crash-exit", action="store_true", help="用 os._exit 模拟真实进程被杀")
    r.add_argument("--fail-tool", default=None, choices=["compensable"], help="让指定工具返回 5xx（演示分叉）")
    r.set_defaults(func=_run)

    for name, fn, doc in [("resume", _resume, "从事件流恢复运行"), ("show", _show, "打印带时间线的轨迹"),
                          ("replay", _replay, "确定性回放（可选反事实覆盖）"),
                          ("fork", _fork, "从第 N 个事件分叉并继续"),
                          ("approve", _approve, "批准/拒绝不可逆工具")]:
        sp = sub.add_parser(name, help=doc)
        sp.add_argument("run_id")
        sp.add_argument("--ledger", default=None)
        sp.add_argument("--max-steps", type=int, default=30)
        if name == "replay":
            sp.add_argument("--override-prompt", default=None)
            sp.add_argument("--override-model", default=None)
            sp.add_argument("--from-step", type=int, default=None)
            sp.add_argument("--timeline", action="store_true")
        if name == "fork":
            sp.add_argument("--at-seq", type=int, required=True)
            sp.add_argument("--system-prompt", default=None)
            sp.add_argument("--model", default=None)
            sp.add_argument("--version", default="v-fork")
            sp.add_argument("--script", default=None)
        if name == "approve":
            sp.add_argument("--deny", action="store_true")
            sp.add_argument("--note", default="")
        sp.set_defaults(func=fn)

    ls = sub.add_parser("ls", help="列出最近的 run")
    ls.add_argument("--limit", type=int, default=20)
    ls.set_defaults(func=_ls)

    st = sub.add_parser("stats", help="运行统计")
    st.set_defaults(func=_stats)

    ss = sub.add_parser("shopsim", help="跑一个 ShopSim 任务")
    ss.add_argument("task_id")
    ss.add_argument("--base-url", default=None)
    ss.add_argument("--api-key", default="EMPTY")
    ss.add_argument("--model", default="local-7b")
    ss.add_argument("--max-steps", type=int, default=16)
    ss.add_argument("--budget-tokens", type=int, default=48000)
    ss.add_argument("--timeout", type=float, default=180.0)
    ss.set_defaults(func=_shopsim)

    ci = sub.add_parser("skills-ci", help="Skill 准出检查")
    ci.add_argument("skill")
    ci.add_argument("--no-regression", action="store_true")
    ci.set_defaults(func=_skills_ci)

    rl = sub.add_parser("release", help="保留集发布评测（唯一入口，会记访问日志）")
    rl.add_argument("--purpose", required=True)
    rl.add_argument("--variants", nargs="+", default=["v_current"])
    rl.add_argument("--log", default="experiments/holdout_access.jsonl")
    rl.add_argument("--max-reads", type=int, default=2)
    rl.add_argument("--eval", action="store_true")
    rl.add_argument("--repeat", type=int, default=1)
    rl.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    rl.add_argument("--model", default="local-7b")
    rl.add_argument("--out", default="experiments/final/holdout.json")
    rl.add_argument("--raw-log", default="experiments/final/holdout.jsonl")
    rl.set_defaults(func=_release)

    lb = sub.add_parser("label", help="人工标注失败轨迹")
    lb.add_argument("results")
    lb.add_argument("--store", default="experiments/labels.jsonl")
    lb.add_argument("--limit", type=int, default=0)
    lb.set_defaults(func=_label)
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        sys.exit(asyncio.run(args.func(args)))
    except KeyboardInterrupt:
        sys.exit(130)
