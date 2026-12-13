# ADR-003：GPU 栈搭建与 vLLM 版本锁定

## 背景
服务器 3×A100-80GB，但：
- `nvidia-smi` 报 `Failed to initialize NVML: Driver/library version mismatch`
  （内核模块 580.178.04，用户态 libcuda/NVML 580.196.07）；
- 没有 docker，不能直接用官方 vLLM 镜像；
- PyPI 直连带宽约 130KB/s，下载 CUDA 依赖会非常慢。

## 验证
1. 编译并运行最小 CUDA 程序（`cudaMalloc` + matmul）→ 3 张卡均可用。说明只有 NVML 用户态不匹配，
   CUDA runtime 正常。
2. `ls /usr/local/cuda/lib64` 有 cublas/cudart 12.9，但 cudnn 只有系统 cudnn8，缺少 cudnn9 与 nccl。

## 决定
- torch 从 aliyun 的 pytorch-wheels 镜像下载**预编译 wheel**（11MB/s），版本 `2.5.1+cu121`；
- 单独安装 `nvidia-cudnn-cu12==9.1.0.70`、`nvidia-nccl-cu12==2.21.5`（断点续传）；
- vLLM 单独 venv（`--system-site-packages` 复用 torch），版本锁定在 `0.6.3.post1`
  （与 torch 2.5.1 兼容；如 pip 强制 2.4.0，则改用与之匹配的 cu121 wheel）。
- NVML 不可用的影响：vLLM 若在初始化时强依赖 pynvml，则退回到 transformers + 自定义
  OpenAI 兼容服务（带 KV 前缀缓存），并在报告中说明；两者都通过 `/metrics` 暴露
  `num_requests_running/waiting`，调度器无需改动。

## 影响
- 压测/调度实验使用同一批固定请求、排除预热、报 p50/p95；
- 若最终只能用 transformers 兜底，AWQ/FP8 消融改为“量化位宽对比”，并在报告中注明
  “不是 vLLM 内核级量化”，不把它包装成 vLLM 的结果。
