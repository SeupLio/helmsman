# 学习率 warmup 与衰减

- **核心思想**：warmup 避免早期大梯度破坏 embedding。
- **适用条件**：大 batch、稀疏 ID 特征。
- **实现要点**：线性 warmup + cosine/step 衰减。
- **参考文献**：Goyal et al., 2017
