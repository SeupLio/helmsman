"""反思式 prompt/skill 优化：从失败轨迹与归因生成候选，在训练集上评估，Pareto 选择。

候选来源（可组合）：
1. LLM 反思：给模型看失败摘要 + 归因，让它改写系统指令（要求最小改动、可解释）；
2. 模板反射：针对高频失败类别追加规则（无需模型，作为兜底与对照）；
3. Skill 索引调整：把最常失败的能力对应 Skill 提到索引前面。
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..llm.gateway import LLMClient, LLMRequest

TEMPLATES = {
    "policy_violation": "执行任何写操作前先调用 policy.search 核对规则；工具返回规则拒绝时不要重试同一调用，改走工单。",
    "argument_error": "调用工具前核对参数：订单号必须来自本会话查询结果；金额不得超过实付金额；不确定就先查询。",
    "tool_selection_error": "只使用工具清单里存在的工具；不确定工具名时先看清单，不要臆造。",
    "planning_error": "把任务拆成：查询事实 → 核对规则 → 执行写操作 → 复核结果，四步都完成后再回复用户。",
    "context_loss": "执行前先重述已确认的关键事实（订单号、金额、会员号），如果缺失就重新查询，不要猜。",
    "hallucinated_fact": "只陈述工具返回过的事实；任何数字都要能在工具结果中找到出处。",
    "environment_error": "工具返回 5xx/超时时最多重试一次，之后向用户说明并转人工，不要假装成功。",
    "budget_exceeded": "优先用一次查询拿到全部信息，避免重复查询；超过 12 步仍无进展就转人工。",
}


@dataclass
class Candidate:
    name: str
    prompt: str
    source: str
    score: float = 0.0
    token_cost: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "source": self.source, "score": self.score,
                "token_cost": self.token_cost, "notes": self.notes, "prompt": self.prompt}


def reflect_templates(current_prompt: str, failure_counts: dict[str, int]) -> list[Candidate]:
    out = []
    ordered = sorted(failure_counts.items(), key=lambda x: -x[1])
    for cat, n in ordered[:3]:
        if cat not in TEMPLATES or n == 0:
            continue
        out.append(Candidate(name=f"tpl_{cat}", prompt=current_prompt + "\n\n【强化规则·" + cat + "】\n" + TEMPLATES[cat],
                             source="template", notes=[f"{cat} 失败 {n} 次"]))
    return out


REFLECT_PROMPT = """你在改进一个电商客服 Agent 的系统指令。下面是当前指令、最近的失败归因统计和失败样例。

要求：
1. 只做最小必要修改，保留原有角色与安全约束；
2. 针对失败类别补充可执行的检查步骤（不要写“要小心”这类空话）；
3. 输出完整的新系统指令，不要输出解释。

当前指令：
{current}

失败统计：
{stats}

失败样例：
{samples}
"""


async def reflect_llm(llm: LLMClient, model: str, current_prompt: str,
                      failure_counts: dict[str, int], samples: list[str],
                      n_candidates: int = 3) -> list[Candidate]:
    stats = json.dumps(failure_counts, ensure_ascii=False)
    sample_text = "\n".join(f"- {s[:300]}" for s in samples[:8])
    out = []
    for i in range(n_candidates):
        req = LLMRequest(model=model, messages=[{"role": "user", "content": REFLECT_PROMPT.format(
            current=current_prompt, stats=stats, samples=sample_text)}],
            params={"temperature": 0.7, "max_tokens": 1200}, call_index=i)
        resp = await llm.complete(req)
        text = (resp.content or "").strip()
        if text:
            out.append(Candidate(name=f"llm_{i}", prompt=text, source="llm",
                                 notes=[f"temperature=0.7, sample={i}"]))
    return out


async def evaluate_candidates(candidates: list[Candidate],
                              eval_fn: Callable[[Candidate], Awaitable[tuple[float, int]]]) -> list[Candidate]:
    for c in candidates:
        score, tokens = await eval_fn(c)
        c.score = score
        c.token_cost = tokens
    return candidates


def pareto_select(candidates: list[Candidate], max_token_growth: float = 0.35,
                  baseline_tokens: int | None = None) -> list[Candidate]:
    """非支配解：分数更高且 token 成本不高于对手；同时限制 token 膨胀。"""
    pool = candidates
    if baseline_tokens:
        limit = baseline_tokens * (1 + max_token_growth)
        pool = [c for c in candidates if c.token_cost <= limit] or candidates
    front = []
    for a in pool:
        dominated = any((b.score >= a.score and b.token_cost <= a.token_cost) and
                        (b.score > a.score or b.token_cost < a.token_cost) for b in pool)
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda c: (-c.score, c.token_cost))


def best_by_score(candidates: list[Candidate]) -> Candidate | None:
    return max(candidates, key=lambda c: (c.score, -c.token_cost), default=None)
