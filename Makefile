.PHONY: help up down health test lint fmt gate exp smoke venv obs skills-ci go-build go-test final-eval recsys

PY ?= python
HELM ?= helm

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | sed 's/:.*## /\t/'

venv:  ## 创建虚拟环境并安装依赖
	python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,store,serving,ml]"

up:  ## 起本地基础设施（pgserver + 观测台；无 docker 见 ADR-002）
	$(PY) scripts/dev_up.py up

down:  ## 停本地基础设施
	$(PY) scripts/dev_up.py down

health:  ## 健康检查
	$(PY) scripts/dev_up.py health

smoke:  ## LLM 协议冒烟（本地假端点或 HELM_SMOKE_URL 指定的真实端点）
	$(PY) scripts/smoke_llm.py

test:  ## 全量测试
	$(PY) -m pytest -q

lint:  ## 静态检查
	ruff check src tests scripts && mypy

gate:  ## 阶段门：make gate PHASE=H1a LEVEL=all
	$(PY) scripts/gate.py $(PHASE) --level $(or $(LEVEL),all)

exp:  ## 运行实验：make exp ID=E6 QUICK=1
	$(PY) scripts/run_experiment.py $(ID) $(if $(QUICK),--quick,)

obs:  ## 起观测台（trace viewer + dashboard）
	PYTHONPATH=src $(PY) -m helmsman.obs.server

skills-ci:  ## Skill 准出：make skills-ci SKILL=examples/skills/refund_policy
	PYTHONPATH=src $(PY) -m helmsman.cli skills-ci $(SKILL)

go-build:  ## 构建 Go 网关
	bash -c 'cd gateway && PATH=/mnt/data_disk_2/lipeishuo/tools/go/bin:$$PATH GOPROXY=https://goproxy.cn,direct go build -o ../bin/helm-gateway .'

go-test:  ## Go 网关单测
	bash scripts/go_test.sh

final-eval:  ## 人工触发：测试集最终评估（唯一读测试集的入口）
	$(PY) scripts/final_eval.py --method $(or $(METHOD),agent)

recsys:  ## 预处理 KuaiRand 并跑基线
	bash -c '$(PY) scripts/build_kuairand.py && $(PY) scripts/run_recsys_baselines.py'
