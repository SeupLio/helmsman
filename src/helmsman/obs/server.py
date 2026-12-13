"""本地观测台：trace viewer（run/step/llm/tool 四级 span 树）+ dashboard + Prometheus 指标。

替代 Langfuse/Grafana 的原因见 ADR-002：运行环境没有 docker 权限，但需要同等的可观测能力。
接口：
  GET /                trace 列表
  GET /trace/{id}      span 树
  GET /dashboard       成功率 / 成本 / TTFT / 缓存命中 / 失败类别
  GET /api/traces       JSON
  POST /api/ingest     导入 spans（供评测脚本上传）
  GET /metrics         Prometheus 文本
  GET /healthz
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .tracing import TraceStore

ROOT = pathlib.Path(__file__).resolve().parents[3]
DB = pathlib.Path(os.environ.get("HELM_TRACE_DB", ROOT / "runs" / "traces.db"))

app = FastAPI(title="Helmsman Observability")
_store: TraceStore | None = None


def store() -> TraceStore:
    global _store
    if _store is None:
        _store = TraceStore(DB)
    return _store


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "db": str(DB), "traces": len(store().traces(1000))}


@app.get("/api/traces")
def api_traces(limit: int = 50) -> JSONResponse:
    return JSONResponse(store().traces(limit))


@app.get("/api/traces/{trace_id}")
def api_trace(trace_id: str) -> JSONResponse:
    return JSONResponse(store().spans(trace_id))


@app.post("/api/ingest")
async def ingest(req: Request) -> dict[str, Any]:
    from .tracing import Span

    payload = await req.json()
    spans = []
    for d in payload.get("spans", payload):
        spans.append(Span(trace_id=d["trace_id"], span_id=d["span_id"], parent_id=d.get("parent_id"),
                          name=d.get("name", ""), kind=d.get("kind", "span"),
                          start_ns=int(d.get("start_ns", 0)), end_ns=int(d.get("end_ns", 0)),
                          attributes=d.get("attributes") or {}, events=d.get("events") or [],
                          status=d.get("status", "ok")))
    store().write(spans)
    return {"ingested": len(spans)}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    traces = store().traces(100)
    rows = "".join(
        f"<tr><td><a href='/trace/{t['trace_id']}'>{t['trace_id']}</a></td><td>{t['spans']}</td>"
        f"<td>{t['errors']}</td><td>{round((t['end_ns'] - t['start_ns']) / 1e6, 1)} ms</td></tr>"
        for t in traces)
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Helmsman Traces</title>
    <style>body{{font-family:ui-sans-serif,system-ui;margin:24px;background:#0b1020;color:#e8ecf5}}
    a{{color:#7cc4ff}}table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #223}}
    .card{{background:#121a33;border:1px solid #223;border-radius:10px;padding:16px;margin-bottom:16px}}
    </style></head><body><h1>Helmsman 轨迹</h1>
    <div class="card"><a href="/dashboard">→ Dashboard</a> · <a href="/metrics">/metrics</a></div>
    <div class="card"><table><tr><th>trace</th><th>spans</th><th>errors</th><th>duration</th></tr>{rows}</table></div>
    </body></html>"""


@app.get("/trace/{trace_id}", response_class=HTMLResponse)
def trace_view(trace_id: str) -> str:
    spans = store().spans(trace_id)
    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for s in spans:
        by_parent.setdefault(s["parent_id"], []).append(s)

    def render(node: dict[str, Any], depth: int) -> str:
        attrs = node.get("attributes") or {}
        key_bits = []
        for k in ("gen_ai.request.model", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                  "gen_ai.usage.cache_read.input_tokens", "gen_ai.tool.name", "tool.side_effect",
                  "llm.cost_usd", "llm.ttft_ms", "tool.error"):
            if k in attrs and attrs[k] not in (None, 0):
                key_bits.append(f"{k.split('.')[-1]}={attrs[k]}")
        color = "#ff6b6b" if node.get("status") == "error" else {"run": "#7cc4ff", "step": "#c3a6ff",
                                                                  "llm": "#6ee7b7", "tool": "#fbbf24"}.get(node["kind"], "#999")
        dur = round((node["end_ns"] - node["start_ns"]) / 1e6, 2)
        kids = "".join(render(c, depth + 1) for c in sorted(by_parent.get(node["span_id"], []),
                                                            key=lambda x: x["start_ns"]))
        return (f"<div style='margin-left:{depth * 18}px;padding:4px 0'>"
                f"<span style='color:{color};font-weight:600'>[{node['kind']}]</span> {node['name']} "
                f"<span style='color:#889'>· {dur} ms · {' '.join(key_bits)}</span>{kids}</div>")

    roots = by_parent.get(None, [])
    body = "".join(render(r, 0) for r in roots)
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Trace {trace_id}</title>
    <style>body{{font-family:ui-monospace,Menlo,monospace;margin:24px;background:#0b1020;color:#e8ecf5}}
    a{{color:#7cc4ff}}</style></head><body><p><a href="/">← 返回</a></p><h2>{trace_id}</h2>{body}</body></html>"""


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    spans = []
    for t in store().traces(200):
        spans.extend(store().spans(t["trace_id"]))
    llm = [s for s in spans if s["kind"] == "llm"]
    tool = [s for s in spans if s["kind"] == "tool"]
    runs = [s for s in spans if s["kind"] == "run"]
    n_ok = sum(1 for r in runs if r.get("status") == "ok")
    succ = n_ok / len(runs) if runs else 0.0
    cost = sum(float((s.get("attributes") or {}).get("llm.cost_usd") or 0) for s in llm)
    tin = sum(int((s.get("attributes") or {}).get("gen_ai.usage.input_tokens") or 0) for s in llm)
    tcached = sum(int((s.get("attributes") or {}).get("gen_ai.usage.cache_read.input_tokens") or 0) for s in llm)
    ttfts = [float((s.get("attributes") or {}).get("llm.ttft_ms")) for s in llm
             if (s.get("attributes") or {}).get("llm.ttft_ms")]
    ttft = sorted(ttfts)[int(len(ttfts) * 0.95)] if ttfts else 0.0
    tools = {}
    for s in tool:
        name = (s.get("attributes") or {}).get("gen_ai.tool.name", "?")
        tools.setdefault(name, {"ok": 0, "err": 0})
        tools[name]["ok" if s.get("status") == "ok" else "err"] += 1
    tool_rows = "".join(f"<tr><td>{k}</td><td>{v['ok']}</td><td>{v['err']}</td></tr>" for k, v in tools.items())
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Helmsman Dashboard</title>
    <style>body{{font-family:ui-sans-serif,system-ui;margin:24px;background:#0b1020;color:#e8ecf5}}
    .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}a{{color:#7cc4ff}}
    .card{{background:#121a33;border:1px solid #223;border-radius:10px;padding:16px}}
    .num{{font-size:28px;font-weight:700;color:#6ee7b7}}table{{border-collapse:collapse;width:100%}}
    td,th{{padding:6px 10px;border-bottom:1px solid #223}}</style></head><body>
    <p><a href="/">← traces</a></p><h1>Helmsman Dashboard</h1>
    <div class="grid">
      <div class="card"><div>运行成功率</div><div class="num">{succ:.1%}</div><div>{len(runs)} runs</div></div>
      <div class="card"><div>累计成本（USD）</div><div class="num">{cost:.4f}</div><div>按价目表估算</div></div>
      <div class="card"><div>p95 TTFT（ms）</div><div class="num">{ttft:.0f}</div><div>n={len(ttfts)}</div></div>
      <div class="card"><div>前缀缓存命中率</div><div class="num">{(tcached / tin if tin else 0):.1%}</div>
        <div>{tcached}/{tin} tokens</div></div>
    </div>
    <div class="card" style="margin-top:16px"><h3>工具调用</h3>
    <table><tr><th>tool</th><th>ok</th><th>error</th></tr>{tool_rows}</table></div>
    </body></html>"""


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    spans = []
    for t in store().traces(200):
        spans.extend(store().spans(t["trace_id"]))
    runs = [s for s in spans if s["kind"] == "run"]
    llm = [s for s in spans if s["kind"] == "llm"]
    n_ok = sum(1 for r in runs if r.get("status") == "ok")
    cost = sum(float((s.get("attributes") or {}).get("llm.cost_usd") or 0) for s in llm)
    tin = sum(int((s.get("attributes") or {}).get("gen_ai.usage.input_tokens") or 0) for s in llm)
    tcached = sum(int((s.get("attributes") or {}).get("gen_ai.usage.cache_read.input_tokens") or 0) for s in llm)
    lines = ["# TYPE helm_runs_total counter", f"helm_runs_total {len(runs)}",
             "# TYPE helm_runs_success_total counter", f"helm_runs_success_total {n_ok}",
             "# TYPE helm_llm_cost_usd_total counter", f"helm_llm_cost_usd_total {cost:.6f}",
             "# TYPE helm_tokens_total counter",
             f'helm_tokens_total{{kind="input"}} {tin}', f'helm_tokens_total{{kind="cached"}} {tcached}']
    return "\n".join(lines) + "\n"


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("HELM_OBS_PORT", "8770")))
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
