"""可观测：从事件流构建四级 span（run / step / llm / tool），属性遵循 OTel GenAI 语义约定。

为什么“事后从事件流建 span”而不是在核心里穿插打点：
- 事件流是唯一真相，span 可以随时重建，不会出现“打点丢了但事件还在”的不一致；
- 离线回放、历史 run、压测数据都能用同一套代码生成 span 树。

导出：默认写 JSONL（可被本地 trace viewer 读取）；配置 HELM_OTLP_ENDPOINT 时同时通过
OTLP/HTTP 导出到任意兼容后端（Langfuse / Phoenix / Jaeger 均可）。
"""
from __future__ import annotations

import json
import pathlib
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..core.events import Event, EventType

GENAI = "gen_ai"


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str
    start_ns: int
    end_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {"trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id,
                "name": self.name, "kind": self.kind, "start_ns": self.start_ns, "end_ns": self.end_ns,
                "duration_ms": round((self.end_ns - self.start_ns) / 1e6, 3),
                "attributes": self.attributes, "events": self.events, "status": self.status}


def _sid(seed: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, seed).hex[:16]


def build_spans(events: list[Event]) -> list[Span]:
    if not events:
        return []
    run_id = str(events[0].run_id)
    trace_id = _sid(run_id)
    run_span = Span(trace_id=trace_id, span_id=_sid(run_id + ":run"), parent_id=None,
                    name=f"run {run_id[:8]}", kind="run",
                    start_ns=int(events[0].created_at.timestamp() * 1e9),
                    end_ns=int(events[-1].created_at.timestamp() * 1e9))
    spans: list[Span] = [run_span]
    step_spans: dict[int, Span] = {}
    llm_spans: dict[int, Span] = {}
    tool_spans: dict[str, Span] = {}
    last_step_span: Span | None = None

    def close(span: Span, ev: Event) -> None:
        span.end_ns = int(ev.created_at.timestamp() * 1e9)

    for ev in events:
        ts = int(ev.created_at.timestamp() * 1e9)
        p = ev.payload
        if ev.type == EventType.RUN_STARTED:
            run_span.attributes.update({
                f"{GENAI}.system": "helmsman", f"{GENAI}.operation.name": "invoke_agent",
                "run.agent_name": p.get("agent_name"), "run.agent_version": p.get("agent_version"),
                f"{GENAI}.request.model": p.get("model"), "run.task": (p.get("task") or "")[:500]})
        elif ev.type == EventType.STEP_STARTED:
            if last_step_span is not None:
                close(last_step_span, ev)
            s = Span(trace_id=trace_id, span_id=_sid(f"{run_id}:step:{p.get('step')}"),
                     parent_id=run_span.span_id, name=f"step {p.get('step')}", kind="step",
                     start_ns=ts, end_ns=ts, attributes={"step": p.get("step")})
            step_spans[int(p.get("step", 0))] = s
            spans.append(s)
            last_step_span = s
        elif ev.type == EventType.LLM_REQUESTED:
            parent = last_step_span.span_id if last_step_span else run_span.span_id
            s = Span(trace_id=trace_id, span_id=_sid(f"{run_id}:llm:{p.get('call_index')}"),
                     parent_id=parent, name=f"llm call {p.get('call_index')}", kind="llm",
                     start_ns=ts, end_ns=ts, attributes={
                         f"{GENAI}.operation.name": "chat", f"{GENAI}.request.model": p.get("model"),
                         "llm.prefix_fingerprint": p.get("prefix_fingerprint"),
                         "llm.context_tokens": p.get("context_tokens"),
                         "llm.request_hash": (p.get("request_hash") or "")[:16]})
            llm_spans[int(p.get("call_index", 0))] = s
            spans.append(s)
        elif ev.type == EventType.LLM_COMPLETED:
            s = llm_spans.get(int(p.get("call_index", 0)))
            if s is not None:
                close(s, ev)
                u = p.get("usage") or {}
                s.attributes.update({
                    f"{GENAI}.usage.input_tokens": u.get("input_tokens", 0),
                    f"{GENAI}.usage.output_tokens": u.get("output_tokens", 0),
                    f"{GENAI}.usage.cache_read.input_tokens": u.get("cached_tokens", 0),
                    "llm.cost_usd": p.get("cost", 0.0),
                    "llm.latency_ms": p.get("latency_ms"),
                    "llm.ttft_ms": p.get("ttft_ms"),
                    "llm.n_tool_calls": len((p.get("response") or {}).get("tool_calls") or [])})
        elif ev.type == EventType.TOOL_REQUESTED:
            parent = last_step_span.span_id if last_step_span else run_span.span_id
            s = Span(trace_id=trace_id, span_id=_sid(f"{run_id}:tool:{ev.idem_key}"),
                     parent_id=parent, name=f"tool {p.get('name')}", kind="tool",
                     start_ns=ts, end_ns=ts, attributes={
                         f"{GENAI}.tool.name": p.get("name"),
                         "tool.side_effect": p.get("side_effect"),
                         "tool.args": json.dumps(p.get("args") or {}, ensure_ascii=False)[:500],
                         "tool.idem_key": ev.idem_key})
            tool_spans[str(ev.idem_key)] = s
            spans.append(s)
        elif ev.type in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED):
            s = tool_spans.get(str(ev.idem_key))
            if s is not None:
                close(s, ev)
                if ev.type == EventType.TOOL_FAILED:
                    s.status = "error"
                    s.attributes["tool.error"] = str(p.get("error"))[:300]
                    s.attributes["tool.error_kind"] = p.get("error_kind")
        elif ev.type == EventType.TOOL_COMPENSATED:
            s = tool_spans.get(str(ev.idem_key))
            if s is not None:
                s.events.append({"name": "compensated", "time_ns": ts})
        elif ev.type in (EventType.RUN_FAILED, EventType.RUN_UNCERTAIN):
            run_span.status = "error"
            run_span.attributes["run.reason"] = p.get("reason")
        elif ev.type == EventType.RUN_COMPLETED:
            run_span.attributes["run.steps"] = p.get("steps")
        elif ev.type == EventType.CONTEXT_COMPACTED:
            run_span.events.append({"name": "context.compacted", "time_ns": ts,
                                    "attributes": {"strategy": p.get("strategy"),
                                                   "before": p.get("before_tokens"),
                                                   "after": p.get("after_tokens")}})
    for s in spans:
        if s.end_ns < s.start_ns:
            s.end_ns = s.start_ns
    return spans


class TraceStore:
    """最小的本地 trace 存储（SQLite）：没有 Langfuse 也能按 run 查看 span 树。"""

    def __init__(self, path: str | pathlib.Path) -> None:
        import sqlite3

        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS spans (
          trace_id TEXT, span_id TEXT PRIMARY KEY, parent_id TEXT, name TEXT, kind TEXT,
          start_ns INTEGER, end_ns INTEGER, status TEXT, attrs TEXT
        );
        CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace_id);
        """)

    def write(self, spans: list[Span]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO spans(trace_id,span_id,parent_id,name,kind,start_ns,end_ns,status,attrs)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [(s.trace_id, s.span_id, s.parent_id, s.name, s.kind, s.start_ns, s.end_ns, s.status,
              json.dumps({"attributes": s.attributes, "events": s.events}, ensure_ascii=False)) for s in spans])
        self.conn.commit()

    def traces(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT trace_id, MIN(start_ns) s, MAX(end_ns) e, COUNT(*) n,"
            " SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) errs FROM spans"
            " GROUP BY trace_id ORDER BY s DESC LIMIT ?", (limit,)).fetchall()
        return [{"trace_id": r["trace_id"], "start_ns": r["s"], "end_ns": r["e"],
                 "spans": r["n"], "errors": r["errs"]} for r in rows]

    def spans(self, trace_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM spans WHERE trace_id=? ORDER BY start_ns", (trace_id,)).fetchall()
        out = []
        for r in rows:
            d = json.loads(r["attrs"])
            out.append({"span_id": r["span_id"], "parent_id": r["parent_id"], "name": r["name"],
                        "kind": r["kind"], "start_ns": r["start_ns"], "end_ns": r["end_ns"],
                        "status": r["status"], **d})
        return out


def export_jsonl(spans: list[Span], path: str | pathlib.Path) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for s in spans:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def export_otlp(spans: list[Span], endpoint: str) -> bool:
    """通过 OTLP/HTTP 导出（需要 opentelemetry-sdk 与 exporter）。失败时返回 False。"""
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except Exception:  # noqa: BLE001
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": "helmsman"}))
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    tracer = provider.get_tracer("helmsman")
    with tracer.start_as_current_span("export") as parent:
        for s in spans:
            ctx = trace.set_span_in_context(parent)
            with tracer.start_as_current_span(s.name, context=ctx) as sp:
                for k, v in s.attributes.items():
                    if v is not None:
                        sp.set_attribute(k, v)
    return True
