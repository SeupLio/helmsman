# 序列池化方式对比

- **核心思想**：mean/sum/attention 三种池化对兴趣表达的粒度不同。
- **适用条件**：序列较短时 mean 已足够；长序列上 attention 更稳。
- **实现要点**：注意除以有效长度，padding 不参与。
- **参考文献**：Covington et al., YouTube DNN, 2016
