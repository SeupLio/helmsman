"""生成 20 张研究方法卡片（研究记忆）。卡片只写方法本身，不直接给代码，避免 Agent 抄代码而不理解。"""
from __future__ import annotations

import pathlib

CARDS = {
    "01_embedding_dim": ("Embedding 维度选择", "维度决定模型容量与过拟合风险的平衡：低维强正则、高维拟合细粒度偏好。",
                         "数据量大、ID 稀疏时收益明显；小数据上高维容易过拟合。", "从 8/16/32 中扫描；配合 embedding 正则或 dropout。",
                         "Guo et al., DeepFM, 2017"),
    "02_feature_crossing": ("显式特征交叉（DCN/DCN-v2）", "用交叉网络显式建模二阶及以上特征交互，减少对 MLP 隐式学习的依赖。",
                            "稠密特征较多、交互信号强时收益明显。", "控制交叉层数与隐藏维一致；与 deep 分支并联。",
                            "Wang et al., DCN V2, 2021"),
    "03_din_attention": ("DIN 目标注意力", "用目标物品对用户历史行为做注意力加权，捕捉“当前候选相关”的兴趣。",
                         "有行为序列、候选与历史相关性强（短视频/电商）。", "激活单元用 [t, s, t-s, t*s]；mask 掉 padding。",
                         "Zhou et al., DIN, 2018"),
    "04_sequence_pooling": ("序列池化方式对比", "mean/sum/attention 三种池化对兴趣表达的粒度不同。",
                            "序列较短时 mean 已足够；长序列上 attention 更稳。", "注意除以有效长度，padding 不参与。",
                            "Covington et al., YouTube DNN, 2016"),
    "05_gru4rec": ("GRU4Rec 序列建模", "用 RNN 建模行为顺序，捕捉时间依赖。",
                   "序列顺序信息强、长度适中。", "训练成本高；可截断 BPTT；与 attention 结合。",
                   "Hidasi et al., GRU4Rec, 2016"),
    "06_shared_bottom": ("Shared-Bottom 多任务", "多任务共享底层表示，降低方差。",
                         "任务相关性强（点击/点赞/长播）。", "任务间冲突大时退化；需要 loss 加权。",
                         "Caruana, 1997"),
    "07_mmoe": ("MMoE 多门控专家", "每个任务一个 gate 选择专家，缓解任务冲突。",
                "任务相关性中等、样本量充足。", "专家数与门控温度要调；注意负载均衡。",
                "Ma et al., MMoE, 2018"),
    "08_ple": ("PLE 渐进式分层提取", "在 MMoE 基础上分离共享与任务专属专家，缓解跷跷板现象。",
               "多任务且存在负迁移。", "实现复杂，先验证 MMoE 是否已足够。", "Tang et al., PLE, 2020"),
    "09_user_activity": ("用户活跃度特征", "曝光数/点击数/活跃天数刻画用户先验，对冷启动与长尾用户有效。",
                         "用户行为分布长尾明显。", "用对数变换；只使用切分点之前的数据。", "工程经验"),
    "10_item_popularity": ("物品热度与校准", "热度是强先验，但会放大马太效应。",
                           "新物品冷启动、曝光分布不均。", "热度分桶而非连续值；注意时间切分后的热度漂移。", "工程经验"),
    "11_position_bias": ("位置偏差建模", "曝光位置影响点击，需与兴趣分离。",
                         "有位置信息且位置分布不均。", "可加位置 embedding 或作为辅助任务；评估时固定位置分布。", "Zhuang et al., 2021"),
    "12_label_smoothing": ("标签平滑", "缓解噪声标签与过自信。",
                           "点击标签噪声大（误点/诱导）。", "平滑系数 0.05–0.1；配合校准评估。", "Szegedy et al., 2016"),
    "13_focal_loss": ("Focal Loss", "降低易分样本权重，聚焦难样本。",
                      "正负样本极不均衡、难样本多。", "γ 取 1–2；注意与 AUC 目标的一致性。", "Lin et al., 2017"),
    "14_dropout": ("Dropout 与特征丢弃", "随机丢弃特征/ID，提升泛化。",
                   "ID 类特征多、易记忆。", "embedding dropout 与 MLP dropout 分开调。", "Srivastava et al., 2014"),
    "15_batchnorm": ("BatchNorm / LayerNorm", "稳定训练、加速收敛。",
                     "深 MLP、学习率较大时。", "小 batch 用 LayerNorm；注意训练/推理一致。", "Ioffe & Szegedy, 2015"),
    "16_lr_warmup": ("学习率 warmup 与衰减", "warmup 避免早期大梯度破坏 embedding。",
                     "大 batch、稀疏 ID 特征。", "线性 warmup + cosine/step 衰减。", "Goyal et al., 2017"),
    "17_emb_regularization": ("Embedding 正则", "对 embedding 施加 L2/稀疏约束，抑制长尾过拟合。",
                              "长尾 ID 多、出现次数少。", "按出现频次分组设置不同正则强度。", "工程经验"),
    "18_hash_embedding": ("哈希 embedding", "把大词表映射到固定桶，控制参数量。",
                          "ID 规模远超显存/参数预算。", "注意哈希冲突；可用双哈希降低冲突。", "Weinberger et al., 2009"),
    "19_two_tower": ("双塔召回", "用户塔/物品塔分离，便于向量检索。",
                     "召回阶段、候选量大。", "训练用 in-batch negative；评估用 Recall@K。", "Yi et al., 2019"),
    "20_calibration": ("概率校准", "把模型输出校准为真实点击率，便于下游出价/排序融合。",
                       "需要概率解释或多模型融合。", "温度缩放/等渗回归；在验证集上拟合。", "Guo et al., 2017"),
}


def main() -> None:
    out = pathlib.Path(__file__).resolve().parents[1] / "src" / "helmsman" / "apps" / "autoresearch" / "cards"
    out.mkdir(parents=True, exist_ok=True)
    for key, (name, idea, when, impl, ref) in CARDS.items():
        text = (f"# {name}\n\n"
                f"- **核心思想**：{idea}\n"
                f"- **适用条件**：{when}\n"
                f"- **实现要点**：{impl}\n"
                f"- **参考文献**：{ref}\n")
        (out / f"{key}.md").write_text(text, encoding="utf-8")
    index = "# 方法卡片索引\n\n" + "\n".join(f"- {key}: {v[0]}" for key, v in CARDS.items()) + "\n"
    (out / "INDEX.md").write_text(index, encoding="utf-8")
    print(f"生成 {len(CARDS)} 张卡片 -> {out}")


if __name__ == "__main__":
    main()
