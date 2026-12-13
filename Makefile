.PHONY: help up down health test lint fmt gate exp smoke venv

PY ?= python
HELM ?= helm

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | sed 's/:.*## /\t/'

venv:  ## 创建虚拟环境并安装开发依赖
	python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,store,serving,ml]"

up:  ## 启动本地基础设施（无 docker 环境时使用 pgserver + 本地服务，见 docs/decisions/ADR-002）
	$(PY) scripts/dev_up.py up

down:  ## 停止本地基础设施
	$(PY) scripts/dev_up.py down

health:  ## 健康检查（Postgres / metrics 服务 / trace store）
	$(PY) scripts/dev_up.py health

smoke:  ## LLM 冒烟：本地 OpenAI 兼容端点完成一次带工具调用的请求
	$(PY) scripts/smoke_llm.py

test:  ## 全量测试
	$(PY) -m pytest -q

lint:  ## 静态检查
	ruff check src tests scripts && mypy

gate:  ## 阶段门自动检查：make gate PHASE=H1a LEVEL=all
	$(PY) scripts/gate.py $(PHASE) --level $(or $(LEVEL),all)

exp:  ## 运行实验：make exp ID=E5 [QUICK=1]
	$(PY) scripts/run_experiment.py $(ID) $(if $(QUICK),--quick,)
