# BatchNorm / LayerNorm

- **核心思想**：稳定训练、加速收敛。
- **适用条件**：深 MLP、学习率较大时。
- **实现要点**：小 batch 用 LayerNorm；注意训练/推理一致。
- **参考文献**：Ioffe & Szegedy, 2015
