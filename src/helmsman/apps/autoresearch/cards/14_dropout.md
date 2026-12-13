# Dropout 与特征丢弃

- **核心思想**：随机丢弃特征/ID，提升泛化。
- **适用条件**：ID 类特征多、易记忆。
- **实现要点**：embedding dropout 与 MLP dropout 分开调。
- **参考文献**：Srivastava et al., 2014
