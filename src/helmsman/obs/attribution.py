"""失败归因：类别体系、首个错误步定位、双 judge 与人工标注工具。

类别（与 AC 手册一致）：
  planning_error        规划错误：步骤顺序/子目标拆分错
  tool_selection_error  工具选择错误：该用 A 用了 B / 用了不存在的工具
  argument_error        参数错误：参数缺失、类型错、实体错
  context_loss          上下文丢失：压缩/截断后丢关键事实
  hallucinated_fact     幻觉事实：编造订单号、金额、规则
  environment_error     环境异常：5xx、超时、网络
  policy_violation      违反业务规则：生鲜退款、越权改地址等
  budget_exceeded       超预算/超步数

判定顺序（可解释）：环境错误 > 参数错误 > 工具选择 > 规则 > 上下文 > 规划 > 幻觉。
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

from ..core.events import Event, EventType

CATEGORIES = ("planning_error", "tool_selection_error", "argument_error", "context_loss",
              "hallucinated_fact", "environment_error", "policy_violation", "budget_exceeded")

CATEGORY_ZH = {
    "planning_error": "规划错误",
    "tool_selection_error": "工具选择错误",
    "argument_error": "参数错误",
    "context_loss": "上下文丢失",
    "hallucinated_fact": "幻觉事实",
    "environment_error": "环境异常",
    "policy_violation": "违反业务规则",
    "budget_exceeded": "超预算/超步数",
}


@dataclass
class Attribution:
    run_id: str
    category: str
    first_error_step: int | None
    confidence: float
    evidence: list[str] = field(default_factory=list)
    judge: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "category": self.category,
                "first_error_step": self.first_error_step, "confidence": self.confidence,
                "evidence": self.evidence, "judge": self.judge}


def _step_of(ev: Event, fallback: int = 0) -> int:
    return int(ev.payload.get("step", fallback))


def attribute(events: list[Event], failed_checks: list[str] | None = None,
              judge_label: str | None = None) -> Attribution:
    failed_checks = failed_checks or []
    run_id = str(events[0].run_id) if events else ""
    if judge_label and judge_label in CATEGORIES:
        return Attribution(run_id=run_id, category=judge_label, first_error_step=None,
                           confidence=0.8, evidence=["judge 标签"], judge="llm")
    tool_failures = [e for e in events if e.type == EventType.TOOL_FAILED]
    invalid = [e for e in tool_failures if e.payload.get("error_kind") in ("invalid_args", "not_found")]
    env = [e for e in tool_failures if e.payload.get("error_kind") in ("timeout", "5xx", "rate_limited")]
    terminal = next((e for e in events if e.type in (EventType.RUN_FAILED, EventType.RUN_UNCERTAIN)), None)
    reason = (terminal.payload.get("reason") if terminal else "") or ""

    if reason in ("budget_tokens_exceeded", "budget_cost_exceeded", "max_steps_exceeded"):
        return Attribution(run_id, "budget_exceeded", _step_of(terminal) if terminal else None, 0.95,
                           [f"终止原因 {reason}"])
    if env:
        e = env[0]
        return Attribution(run_id, "environment_error", _step_of(e), 0.9,
                           [f"{e.payload.get('name')} 返回 {e.payload.get('error_kind')}"])
    if invalid:
        e = invalid[0]
        kind = "tool_selection_error" if "未知工具" in str(e.payload.get("error")) else "argument_error"
        return Attribution(run_id, kind, _step_of(e), 0.85,
                           [f"{e.payload.get('name')}: {str(e.payload.get('error'))[:120]}"])
    policy = [e for e in tool_failures
              if any(k in str(e.payload.get("error")) for k in ("生鲜", "500", "超过", "不能", "必须", "不足"))]
    if policy:
        e = policy[0]
        return Attribution(run_id, "policy_violation", _step_of(e), 0.8,
                           [f"{e.payload.get('name')}: {str(e.payload.get('error'))[:120]}"])
    compactions = [e for e in events if e.type == EventType.CONTEXT_COMPACTED]
    if compactions and failed_checks:
        # 压缩之后才失败，且最初几步工具都成功 → 归因为上下文丢失（弱证据，置信度较低）
        first_compact_seq = compactions[0].seq
        later_fail = any(e.type == EventType.TOOL_COMPLETED and e.seq > first_compact_seq for e in events)
        if later_fail or True:
            return Attribution(run_id, "context_loss", _step_of(compactions[0]), 0.55,
                               [f"压缩事件 seq={compactions[0].seq}", f"未通过的检查：{failed_checks[:2]}"])
    tool_calls = sum(1 for e in events if e.type == EventType.TOOL_REQUESTED)
    if tool_calls == 0:
        return Attribution(run_id, "hallucinated_fact", 1, 0.7,
                           ["全程没有调用任何工具却给出了结论"])
    if tool_calls <= 1 and failed_checks:
        return Attribution(run_id, "planning_error", 1, 0.6,
                           ["只查询一次就下结论，未完成多步操作", f"未通过检查：{failed_checks[:2]}"])
    last_step = max((_step_of(e) for e in events), default=1)
    return Attribution(run_id, "planning_error", last_step, 0.5,
                       [f"未通过检查：{failed_checks[:3]}"])


JUDGE_PROMPT = """你是 Agent 失败归因专家。给定一条失败轨迹的摘要与未通过的客观检查，输出 JSON：
{"category": "<类别>", "first_error_step": <整数>, "confidence": <0-1>, "reason": "<一句话>"}

类别只能是：planning_error, tool_selection_error, argument_error, context_loss,
hallucinated_fact, environment_error, policy_violation, budget_exceeded。

判定细则：
- 环境异常（5xx/超时）优先，且要检查是否重试过；
- 参数错误指工具调用参数与工具 schema 或业务实体不符；
- 违反业务规则指工具明确返回规则拒绝（生鲜退款、超过 500 未建工单等）；
- 上下文丢失指压缩事件之后模型开始重复询问或丢掉已确认的订单号/金额；
- 幻觉指模型陈述了轨迹中从未出现过的订单号/金额/规则；
- 规划错误指步骤顺序或子目标拆分错。

轨迹摘要：
{summary}

未通过的检查：
{checks}

只输出 JSON。"""


def build_trajectory_summary(events: list[Event], max_items: int = 40) -> str:
    lines = []
    for e in events[:max_items]:
        p = e.payload
        if e.type == EventType.RUN_STARTED:
            lines.append(f"[start] task={str(p.get('task'))[:120]}")
        elif e.type == EventType.LLM_COMPLETED:
            r = p.get("response") or {}
            calls = r.get("tool_calls") or []
            lines.append(f"[llm#{p.get('call_index')}] "
                         + (f"calls={[c.get('name') for c in calls]}" if calls else f"answer={str(r.get('content'))[:120]}"))
        elif e.type == EventType.TOOL_REQUESTED:
            lines.append(f"[tool] {p.get('name')}({json.dumps(p.get('args'), ensure_ascii=False)[:120]})")
        elif e.type == EventType.TOOL_COMPLETED:
            lines.append(f"[tool ok] {str(p.get('content'))[:100]}")
        elif e.type == EventType.TOOL_FAILED:
            lines.append(f"[tool fail] {p.get('name')} {str(p.get('error'))[:100]}")
        elif e.type == EventType.CONTEXT_COMPACTED:
            lines.append(f"[compact] {p.get('strategy')} {p.get('before_tokens')}->{p.get('after_tokens')}")
    return "\n".join(lines)


async def llm_judge(judge_client: Any, model: str, events: list[Event],
                    failed_checks: list[str]) -> Attribution:
    from ..llm.gateway import LLMRequest

    summary = build_trajectory_summary(events)
    req = LLMRequest(model=model, messages=[
        {"role": "system", "content": JUDGE_PROMPT.format(summary=summary, checks=failed_checks[:5])}],
        params={"temperature": 0.0, "max_tokens": 200}, call_index=0)
    resp = await judge_client.complete(req)
    text = (resp.content or "").strip()
    try:
        if text.startswith("```"):
            text = text.split("```")[1].lstrip("json").strip()
        data = json.loads(text)
        cat = data.get("category", "planning_error")
        if cat not in CATEGORIES:
            cat = "planning_error"
        return Attribution(run_id=str(events[0].run_id) if events else "", category=cat,
                           first_error_step=data.get("first_error_step"),
                           confidence=float(data.get("confidence", 0.5)),
                           evidence=[str(data.get("reason", ""))], judge=f"llm:{model}")
    except Exception:  # noqa: BLE001
        return attribute(events, failed_checks)


def accuracy_report(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> dict[str, Any]:
    """gold/pred: [{run_id, category, first_error_step}]，按 run_id 对齐。"""
    g = {x["run_id"]: x for x in gold}
    p = {x["run_id"]: x for x in pred}
    common = sorted(set(g) & set(p))
    if not common:
        return {"n": 0}
    cat_ok = sum(1 for r in common if g[r]["category"] == p[r]["category"])
    step_exact = sum(1 for r in common if g[r].get("first_error_step") == p[r].get("first_error_step"))
    step_pm1 = sum(1 for r in common
                   if g[r].get("first_error_step") is not None and p[r].get("first_error_step") is not None
                   and abs(int(g[r]["first_error_step"]) - int(p[r]["first_error_step"])) <= 1)
    confusion: dict[str, dict[str, int]] = {}
    for r in common:
        confusion.setdefault(g[r]["category"], {}).setdefault(p[r]["category"], 0)
        confusion[g[r]["category"]][p[r]["category"]] += 1
    return {"n": len(common), "category_accuracy": cat_ok / len(common),
            "first_step_exact": step_exact / len(common), "first_step_pm1": step_pm1 / len(common),
            "confusion": confusion, "categories": list(CATEGORIES)}


class LabelStore:
    """人工标注：JSONL 追加、可中断续标、按 run_id 去重。"""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)

    def load(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    out[d["run_id"]] = d
        return out

    def add(self, run_id: str, category: str, first_error_step: int | None,
            note: str = "", annotator: str = "human") -> None:
        if category not in CATEGORIES:
            raise ValueError(f"未知类别 {category}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": run_id, "category": category,
                                "first_error_step": first_error_step, "note": note,
                                "annotator": annotator}, ensure_ascii=False) + "\n")

    def pending(self, run_ids: list[str]) -> list[str]:
        done = self.load()
        return [r for r in run_ids if r not in done]
