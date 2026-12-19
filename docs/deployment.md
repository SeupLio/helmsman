# 最小部署拓扑与运行演示

> 目标：给出一个**单机可复现**的最小拓扑（不是生产集群），以及从零跑通的命令。
> 主线是 Agent 运行时可靠性；本文件只描述如何把已有组件拼起来跑。

## 1. 单机拓扑

```
                 ┌─────────────────────────────────────────────┐
                 │  Client / CLI（helm run / resume / replay）  │
                 └───────────────────┬─────────────────────────┘
                                     │
                 ┌───────────────────▼─────────────────────────┐
                 │  Helmsman Kernel（事件溯源执行循环）           │
                 │  · ContextAssembler / ToolRegistry / Guard    │
                 └───────┬───────────────────────────┬─────────┘
                         │                           │
        ┌────────────────▼──────────────┐   ┌────────▼────────────────────┐
        │ Event Store                   │   │ LLM Gateway（录制/回放）     │
        │  · Postgres（HELM_DSN，生产/  │   │  · scripted（无模型演示）    │
        │    并发/集成测试）            │   │  · local_server（transformers│
        │  · SQLite（默认，本地演示）    │   │    + 前缀 KV 缓存）          │
        └───────────────────────────────┘   │  · vLLM / 任意 OpenAI 兼容端 │
                                            └─────────────────────────────┘
                         ┌───────────────────────────┐
                         │ 观测（可选）               │
                         │  obs/server.py /dashboard │
                         │  /metrics · trace viewer  │
                         └───────────────────────────┘
```

组件与端口（本地开发常用）：

| 组件 | 启动方式 | 默认地址 |
|---|---|---|
| Postgres（pgserver，可选） | `make up` / `python scripts/dev_up.py up` | 由 `dev_up.py` 输出 DSN |
| 本地推理服务 | `python -m helmsman.serving.local_server --model <path> --port 19555` | `http://127.0.0.1:19555/v1` |
| 观测台 | `make obs` | `http://127.0.0.1:8080`（以实际输出为准） |
| Go 网关（可选） | `make go-build && ./bin/helm-gateway` | 见 `gateway/` 配置 |

## 2. 三种运行模式

### 2.1 无模型脚本演示（最快，验证内核）

```bash
# 默认使用 SQLite（runs/helm.db），不需要 Postgres / GPU
helm run examples/refund_demo.yaml --llm scripted
helm show <run_id>
helm replay <run_id>
```

### 2.2 本地真实模型（transformers + 前缀 KV 缓存）

```bash
python -m helmsman.serving.local_server --model <模型路径> --port 19555
helm run examples/refund_demo.yaml --llm local --model local-1.5b
```

### 2.3 生产风格（Postgres + 外部 OpenAI 兼容端点）

```bash
export HELM_DSN="postgresql://postgres:postgres@127.0.0.1:5432/helmsman"
export HELM_LLM_BASE_URL="http://127.0.0.1:19555/v1"
helm run examples/refund_demo.yaml --llm local --model qwen3.5-9b
```

> 环境变量名以 `src/helmsman/config.py` 的 `Settings.from_env()` 为准：
> `HELM_DSN`（存在则用 Postgres，否则 SQLite）、`HELM_SQLITE`、`HELM_LLM_BASE_URL` 等。

## 3. 存储选择与并发边界

| 存储 | 适用场景 | 并发语义 | 不适用 |
|---|---|---|---|
| Postgres | 多进程/多协程、生产、E13 并发验证 | run 级 `pg_advisory_xact_lock` + `(run_id, seq)` 主键 + `(run_id, idem_key, type)` 唯一索引；冲突抛 `ConcurrencyError` | 需要分库分表/跨地域（未实现） |
| SQLite | 单测、本地演示、无 Postgres 环境 | 进程内 `RLock` 串行 + 主键/唯一索引；同进程并发 1 成功其余失败 | **跨进程并发写**（请改用 Postgres） |

E13 实测（真实 Postgres）：16 个独立 run 并发写 320 条事件全部成功且 seq 连续（约 3,217 events/s）；
同一 run 或同一幂等键 8 写者竞争时恰好 1 个成功、其余 7 个 `ConcurrencyError`；
4 写者逐条追加 100 条事件经 225 次冲突重试后全部落库且 seq 连续。详见 `experiments/E13/RUNCARD.md`。

## 4. 故障与重试边界

- **LLM 端点**：5xx / 429 / 超时按指数退避重试（默认最多 4 次）；4xx 不重试，立即失败。
- **数据库不可用**：连接失败显式抛错（E13 实测 `ConnectionRefusedError`，5.7ms 内失败），不假装成功。
- **进程崩溃**：事件边界真实进程退出后 `resume` 可恢复；不可逆工具在途崩溃进入 `uncertain` 交人工。
- **未做**：多机主从切换、长时间压测、跨进程 SQLite、真实 GPU 服务压测。

## 5. 观测

```bash
make obs                      # 本地 trace viewer + /dashboard
curl -s http://127.0.0.1:19555/metrics | head
```

`/dashboard` 提供成功率、成本、p95 TTFT、缓存命中、工具错误分布；具体端口以 `obs/server.py` 输出为准。
