# ADR-002：无 docker 权限下的基础设施替代方案

## 背景
计划书要求 `infra/compose.yaml` 一键起 Postgres(+pgvector)、Langfuse、Prometheus、Grafana、MLflow。
实际环境：普通用户 `lipeishuo` 不在 docker 组，`docker ps` 返回 permission denied，无法启动任何容器；
`/mnt/data_disk_2` 有 200+GB 可用空间，但根分区仅剩 ~1GB。

## 可选方案
1. 申请 docker 权限 / root：不可行（无审批渠道，且不允许改系统配置）。
2. 用 pip 安装并运行等价服务：
   - **Postgres**：`pgserver`（真实 PostgreSQL 16 二进制，数据目录 `runs/pgdata`）；
   - **观测**：自研 `helmsman.obs.server`（trace viewer + dashboard + `/metrics`），替代 Langfuse/Grafana；
   - **实验血缘**：JSONL（`experiments/E10/lineage.jsonl`）+ 可选 `mlflow`（file store）。
3. 全部用 SQLite，放弃真实 Postgres 集成测试：不满足“事件存储用真实 Postgres”的硬门槛。

## 决定
采用方案 2。`make up/health/down` 走 `scripts/dev_up.py`；`infra/compose.yaml` 仍然保留，
供有 docker 的环境一键起标准组件。OTel 打点通过 `EXPORT_OTLP`/`HELM_OTLP_ENDPOINT` 可随时切到
Langfuse/Phoenix（`obs/tracing.py::export_otlp`），代码不绑定本地实现。

## 对验收的影响
- 集成测试仍然跑**真实 Postgres**（pgserver），不是内存假存储。
- “Langfuse 中看到 span 树”改为“本地 trace viewer 中看到同一棵 span 树”，人工验收动作等价；
  span 属性遵循 GenAI 语义约定，切换后端不需要改业务代码。
- Grafana 看板改为 `/dashboard`（成功率、成本、p95 TTFT、缓存命中、工具错误分布）。

## 后续
拿到 docker 权限后：`docker compose -f infra/compose.yaml up -d`，把 `HELM_OTLP_ENDPOINT` 指向
Langfuse，即可获得原生 Langfuse UI；其余代码零改动。
