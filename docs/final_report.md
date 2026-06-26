# 面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱

## 技术摘要

本文使用完整 MOOCCube 数据集研究在线课程下一门推荐问题。实验没有抽样用户或课程，采用 leave-one-out 划分，对 95,423 名可评估用户进行全候选课程排序评估。主要结论是：在该数据集平均序列长度仅 3.43、目标课程高度头部集中的条件下，MC、ItemKNN 和 SASRec 是强基线；当前轻量 KG-SASRec 没有在整体指标上超过 SASRec，但在探索型样本上接近 SASRec，并提供可解释路径。负结果说明课程知识图谱不是简单加权即可提升推荐精度，真正有效的方案需要概念去噪、关系类型建模和阶段自适应融合。

## 1. 关键发现与视觉证据

#### 图 1 完整数据实验规模概览

![图 1 完整数据实验规模概览](../results/figures/dataset_overview_cards.png)

图注：完整数据包含 199k 用户、706 门课程和 682k 交互，评估样本为 95k 用户。

#### 图 2 用户学习序列高度偏短

![图 2 用户学习序列高度偏短](../results/figures/user_sequence_lengths.png)

图注：大部分用户只有很短的课程历史，解释了简单转移模型很强。

#### 图 3 短历史用户占据主体

![图 3 短历史用户占据主体](../results/figures/sequence_length_segments.png)

图注：短历史用户占多数，深度序列模型可利用的历史上下文有限。

#### 图 4 课程交互呈明显头部集中

![图 4 课程交互呈明显头部集中](../results/figures/course_long_tail.png)

图注：头部课程吸收大量交互，长尾推荐难度高。

#### 图 5 Top 课程解释了热门偏置来源

![图 5 Top 课程解释了热门偏置来源](../results/figures/top_courses_by_interactions.png)

图注：热门课程集中在少数高注册课程上，PopRec/MC 因此拥有强基线。

#### 图 6 类别覆盖不均衡

![图 6 类别覆盖不均衡](../results/figures/category_distribution.png)

图注：类别既影响 same_category 边，也影响不同主题课程的曝光机会。

#### 图 7 注册行为横跨多个学期

![图 7 注册行为横跨多个学期](../results/figures/enrollment_timeline_monthly.png)

图注：时间戳不是随机字段，leave-one-out 划分有时间顺序基础。

#### 图 8 知识图谱节点由概念主导

![图 8 知识图谱节点由概念主导](../results/figures/kg_node_composition.png)

图注：概念数量巨大，提供语义覆盖也带来噪声风险。

#### 图 9 图谱边集中在概念共现和概念层级

![图 9 图谱边集中在概念共现和概念层级](../results/figures/kg_relation_composition.png)

图注：课程推荐真正需要的课程级约束边不足。

#### 图 10 课程概念数差异很大

![图 10 课程概念数差异很大](../results/figures/course_concept_distribution.png)

图注：概念数量分布提示 KG 需要去噪和归一化。

#### 图 11 高频泛化概念是 KG 噪声来源

![图 11 高频泛化概念是 KG 噪声来源](../results/figures/concept_frequency_top20.png)

图注：泛化概念解释了 KG 融合未稳定提升整体精度。

#### 图 16 MC、ItemKNN、SASRec 构成强基线

![图 16 MC、ItemKNN、SASRec 构成强基线](../results/figures/model_comparison.png)

图注：KG-SASRec 没有在整体 NDCG@10 上超过 SASRec。

#### 图 17 多指标热力图显示排序基本一致

![图 17 多指标热力图显示排序基本一致](../results/figures/model_metric_heatmap.png)

图注：主结论不是单个指标偶然造成。

#### 图 18 召回率和排序质量没有明显背离

![图 18 召回率和排序质量没有明显背离](../results/figures/recall_ndcg_tradeoff.png)

图注：KG-SASRec 在 Recall@10 接近 SR-GNN，但排序质量低于 SASRec。

#### 图 19 相对 SASRec 的差值暴露 KG 融合损失

![图 19 相对 SASRec 的差值暴露 KG 融合损失](../results/figures/model_gap_vs_sasrec.png)

图注：知识图谱信号在当前融合方式下拉低整体排序指标。

#### 图 20 消融实验显示序列信号仍是主贡献

![图 20 消融实验显示序列信号仍是主贡献](../results/figures/ablation_ndcg.png)

图注：KG 模块没有稳定提升整体指标，是论文需要正视的负结果。

#### 图 21 关系级消融当前无法区分贡献

![图 21 关系级消融当前无法区分贡献](../results/figures/relation_ablation_diagnostic.png)

图注：这是实现和方法设计的真实局限，应在报告中说明。

#### 图 22 长尾课程几乎无法被命中

![图 22 长尾课程几乎无法被命中](../results/figures/tail_recall.png)

图注：知识图谱未能缓解长尾命中问题。

#### 图 23 测试目标主要落在头部课程

![图 23 测试目标主要落在头部课程](../results/figures/tail_user_mix.png)

图注：整体指标对长尾改善不敏感，需要单独分组报告。

#### 图 24 SASRec 在各历史长度组都保持领先

![图 24 SASRec 在各历史长度组都保持领先](../results/figures/history_length_heatmap.png)

图注：当前 KG 融合没有解决短历史用户问题。

#### 图 25 KG 信号只在探索组接近 SASRec

![图 25 KG 信号只在探索组接近 SASRec](../results/figures/stage_analysis_ndcg.png)

图注：KG-SASRec 对探索型样本略有价值，但深化阶段被 SASRec 拉开。

#### 图 26 探索组是 KG 融合最接近成功的场景

![图 26 探索组是 KG 融合最接近成功的场景](../results/figures/stage_gain_vs_sasrec.png)

图注：后续应在探索阶段增强 KG，在深化阶段回退到序列模型。

#### 图 27 KG 权重越高，整体指标越低

![图 27 KG 权重越高，整体指标越低](../results/figures/kg_weight_sensitivity.png)

图注：当前 KG 信号应被谨慎使用，不能简单加权增强。

#### 图 28 阶段门控未带来整体提升

![图 28 阶段门控未带来整体提升](../results/figures/stage_gate_sensitivity.png)

图注：当前阶段门控是一个待改进模块，而非已验证增益。

#### 图 29 动态门控值集中在较窄区间

![图 29 动态门控值集中在较窄区间](../results/figures/stage_gate_distribution.png)

图注：门控没有拉开足够差异，是效果不佳的原因之一。

#### 图 30 MC 拥有最高效果/成本比

![图 30 MC 拥有最高效果/成本比](../results/figures/efficiency_tradeoff.png)

图注：课程项目应把简单模型作为强基线，而不能只堆复杂模型。

#### 图 31 训练成本跨度超过三个数量级

![图 31 训练成本跨度超过三个数量级](../results/figures/training_time_by_model.png)

图注：效率分析是课程项目中选择可复现方案的重要依据。

#### 图 32 有路径不等于有高质量因果解释

![图 32 有路径不等于有高质量因果解释](../results/figures/interpretability_case_cards.png)

图注：当前解释能给出线索，但共享概念质量参差不齐。

#### 图 33 多案例注意力近似热力图比单行图更可读

![图 33 多案例注意力近似热力图比单行图更可读](../results/figures/attention_heatmap_case.png)

图注：部分命中依赖极弱的概念重合，解释质量需要人工审查。

#### 图 34 KG 路径图需要同时展示价值与噪声

![图 34 KG 路径图需要同时展示价值与噪声](../results/figures/kg_path_case.png)

图注：解释路径可读性提高后，更容易发现共享概念泛化问题。

## 2. 研究范围、数据和指标定义

推荐任务定义为：给定用户历史课程序列 `S_u=[c_1,c_2,...,c_t]`，预测其下一门课程 `c_{t+1}`，输出 Top-K 推荐列表。实验采用全候选排序，不使用负采样评估。指标包括 Recall@5/10/20、NDCG@5/10/20 和 MRR。

完整数据统计：

| Metric                 | Value                                    |
| --- | --- |
| Source                 | official_mooccube_full:data/raw/MOOCCube |
| Users                  | 199199                                   |
| Courses                | 706                                      |
| Interactions           | 682753                                   |
| Evaluable users        | 95423                                    |
| Knowledge graph edges  | 511172                                   |
| Mean sequence length   | 3.4275                                   |
| Median sequence length | 2.0                                      |
| Sparsity               | 0.995145                                 |

KG 统计：

| Type                      | Count  |
| --- | --- |
| course_nodes              | 706    |
| concept_nodes             | 114843 |
| teacher_nodes             | 525    |
| category_nodes            | 141    |
| edge_concept_cooccur      | 264342 |
| edge_concept_parent       | 114475 |
| edge_concept_prerequisite | 905    |
| edge_has_category         | 706    |
| edge_has_concept          | 53708  |
| edge_same_category        | 75592  |
| edge_same_teacher         | 738    |
| edge_taught_by            | 706    |

数据划分采用 leave-one-out：最后一门课程作为测试目标，倒数第二门课程作为验证目标，其余课程作为训练历史。少于 3 门课程的用户无法构造完整 train/validation/test，因此只进入数据画像，不进入下一门预测评估。

## 3. 方法和实验设计

#### 图 12 实验流程从完整数据到分组诊断闭环

![图 12 实验流程从完整数据到分组诊断闭环](../results/figures/method_pipeline.png)

图注：项目不只跑主表，还包含数据、KG、分组、敏感性和解释诊断。

#### 图 13 Leave-one-out 划分保证时间顺序

![图 13 Leave-one-out 划分保证时间顺序](../results/figures/data_split_protocol.png)

图注：评估任务是下一门课程预测，而不是随机分类。

#### 图 14 阶段门控试图区分探索和深化

![图 14 阶段门控试图区分探索和深化](../results/figures/stage_gate_mechanism.png)

图注：门控设计合理但实验显示当前函数还不够稳定。

#### 图 15 课程知识图谱 schema

![图 15 课程知识图谱 schema](../results/figures/kg_schema.png)

图注：图谱提供可解释路径，但关系质量决定融合收益。

基线模型包括 PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG。KG-SASRec 使用 SASRec 序列分数、LightGCN-KG 图谱分数和学习阶段门控进行线性融合：

```text
score(u, i) = (1 - alpha_u) * score_seq(u, i) + alpha_u * score_kg(u, i)
```

其中 `alpha_u` 由历史课程与当前课程知识点重合度近似决定。探索阶段提高 KG 权重，深化阶段回退到序列信号。

## 4. 主实验结果

主模型对比：

| Model       | Recall@10 | NDCG@10  | MRR      |
| --- | --- | --- | --- |
| MC          | 0.335003  | 0.186380 | 0.158952 |
| ItemKNN     | 0.320772  | 0.180025 | 0.153905 |
| SASRec      | 0.306635  | 0.172644 | 0.148567 |
| SR-GNN      | 0.258156  | 0.133862 | 0.111922 |
| KG-SASRec   | 0.259581  | 0.131508 | 0.110038 |
| GRU4Rec     | 0.230081  | 0.120658 | 0.102954 |
| PopRec      | 0.227608  | 0.118695 | 0.100747 |
| LightGCN-KG | 0.227209  | 0.118576 | 0.100683 |

结果显示 MC 的 NDCG@10 为 0.186380，ItemKNN 为 0.180025，SASRec 为 0.172644，均高于 KG-SASRec 的 0.131508。该结果说明短序列课程注册数据中，一阶转移和共现关系已经非常强；当前 KG 融合没有提供足够干净的增量信号。

## 5. 消融、分组和鲁棒性

消融实验：

| Variant              | Recall@10          | NDCG@10            | MRR                | RelativeDrop        |
| --- | --- | --- | --- | --- |
| KG-SASRec            | 0.2595810234429854 | 0.1315082094050219 | 0.1100380109948876 | 0.0                 |
| w/o KG               | 0.3066346687905432 | 0.1726441640490917 | 0.1485666167970765 | -0.3128014200039662 |
| w/o StageGate        | 0.2666757490332519 | 0.1344566032829929 | 0.1119229623793128 | -0.0224198465731557 |
| w/o FusionGate       | 0.2482210787755572 | 0.1270349878948497 | 0.1075846630731294 | 0.0340147701075864  |
| Only-KG              | 0.227209373002316  | 0.118575975510482  | 0.1006828697324287 | 0.0983378448619195  |
| Only-Seq             | 0.3066346687905432 | 0.1726441640490917 | 0.1485666167970765 | -0.3128014200039662 |
| w/o Prerequisite     | 0.2595810234429854 | 0.1315082094050219 | 0.1100380109948876 | 0.0                 |
| w/o Concept          | 0.2595810234429854 | 0.1315082094050219 | 0.1100383793196885 | 0.0                 |
| w/o Teacher/Category | 0.2595810234429854 | 0.1315082094050219 | 0.1100379989657807 | 0.0                 |

长尾课程分析：

| Model       | Group  | Recall@10          | NDCG@10            | Users |
| --- | --- | --- | --- | --- |
| PopRec      | Head   | 0.2580771652981927 | 0.1345850269288907 | 84157 |
| PopRec      | Middle | 0.0                | 0.0                | 10104 |
| PopRec      | Tail   | 0.0                | 0.0                | 1162  |
| SASRec      | Head   | 0.3466021840132134 | 0.1952613372275473 | 84157 |
| SASRec      | Middle | 0.0089073634204275 | 0.0040692506925749 | 10104 |
| SASRec      | Tail   | 0.0008605851979345 | 0.0004302925989672 | 1162  |
| LightGCN-KG | Head   | 0.2576256282899818 | 0.1344496038491952 | 84157 |
| LightGCN-KG | Middle | 0.0                | 0.0                | 10104 |
| LightGCN-KG | Tail   | 0.0                | 0.0                | 1162  |
| KG-SASRec   | Head   | 0.2943308340363844 | 0.1491130608987417 | 84157 |
| KG-SASRec   | Middle | 0.0                | 0.0                | 10104 |
| KG-SASRec   | Tail   | 0.0                | 0.0                | 1162  |

历史长度分析：

| Model       | Group  | Recall@10          | NDCG@10            | Users |
| --- | --- | --- | --- | --- |
| PopRec      | Long   | 0.0502283105022831 | 0.0210534324149702 | 219   |
| PopRec      | Medium | 0.088829071332436  | 0.0442953972316877 | 2972  |
| PopRec      | Short  | 0.2325006505334374 | 0.1213246540136091 | 92232 |
| SASRec      | Long   | 0.0821917808219178 | 0.042607696387595  | 219   |
| SASRec      | Medium | 0.1389636608344549 | 0.0711147059152232 | 2972  |
| SASRec      | Short  | 0.3125704744557203 | 0.1762245215821792 | 92232 |
| LightGCN-KG | Long   | 0.0502283105022831 | 0.0209875197157841 | 219   |
| LightGCN-KG | Medium | 0.0884925975773889 | 0.0441411976380517 | 2972  |
| LightGCN-KG | Short  | 0.2320994882470292 | 0.1212062126478736 | 92232 |
| KG-SASRec   | Long   | 0.0684931506849315 | 0.0275704596697523 | 219   |
| KG-SASRec   | Medium | 0.1016150740242261 | 0.0491144648039687 | 2972  |
| KG-SASRec   | Short  | 0.2651249024199844 | 0.1344099851026795 | 92232 |

学习阶段分析：

| Model     | Group   | NDCG@10            | Recall@10          | Users |
| --- | --- | --- | --- | --- |
| GRU4Rec   | Deepen  | 0.1984104436165538 | 0.3622217485307104 | 32839 |
| GRU4Rec   | Explore | 0.0675237524365555 | 0.1320139328689043 | 31580 |
| GRU4Rec   | Mixed   | 0.0924264231561706 | 0.1900077409366533 | 31004 |
| SASRec    | Deepen  | 0.3100110628440568 | 0.5026645147537988 | 32839 |
| SASRec    | Explore | 0.0642433825822011 | 0.1401519949335022 | 31580 |
| SASRec    | Mixed   | 0.1375617582045731 | 0.2685782479680041 | 31004 |
| KG-SASRec | Deepen  | 0.214891693870872  | 0.399616309875453  | 32839 |
| KG-SASRec | Explore | 0.0674930946339621 | 0.1451551614946168 | 31580 |
| KG-SASRec | Mixed   | 0.1083940008543837 | 0.2278093149271061 | 31004 |

效率分析：

| Model       | TrainTimeSec | Params | Recall@10          | NDCG@10            |
| --- | --- | --- | --- | --- |
| PopRec      | 0.0484       | 0      | 0.2276075998449011 | 0.1186954100296014 |
| ItemKNN     | 2.2696       | 0      | 0.3207717217023149 | 0.180024687220911  |
| MC          | 0.2382       | 0      | 0.3350030914978569 | 0.1863801300991421 |
| SR-GNN      | 1.3882       | 0      | 0.2581557905326808 | 0.1338615967795183 |
| LightGCN-KG | 2.6303       | 0      | 0.227209373002316  | 0.118575975510482  |
| GRU4Rec     | 40.3297      | 116163 | 0.2300807981304297 | 0.1206584312315097 |
| SASRec      | 65.3956      | 127875 | 0.3066346687905432 | 0.1726441640490917 |
| KG-SASRec   | 68.0259      | 127875 | 0.2595810234429854 | 0.1315082094050219 |

## 6. 局限和不确定性

1. 关系级消融当前无法区分不同 KG 关系贡献，说明轻量 KG scorer 对关系类型使用不足。
2. 高频泛化概念会连接语义不相近的课程，导致图谱信号噪声偏高。
3. MOOCCube 注册序列较短，深度模型训练样本有限；本项目为了 CPU 可复现，对每个可评估用户构造一个 next-item 样本，没有展开全部前缀。
4. 当前模型没有纳入视频观看时长、练习成绩、完成率等学习效果信号，因此不能说明真实学习收益。

## 7. 后续改进方向

1. 对课程概念做 IDF/频率去噪，降低“作业、使用、努力”等泛化概念权重。
2. 按关系类型学习权重，区分 has_concept、same_teacher、same_category、concept_prerequisite 的贡献。
3. 使用验证集选择 `kg_alpha` 和阶段门控参数，而不是固定启发式参数。
4. 设计阶段自适应回退：探索阶段增强 KG，深化阶段更多采用 SASRec。
5. 引入多行为数据，包括观看、练习、完成率和课程文本表示。
