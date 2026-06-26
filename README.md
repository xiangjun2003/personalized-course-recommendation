# 面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱

本项目是《智能商务》课程问题驱动类论文项目。研究对象是知识付费/MOOC 平台中的“下一门课程推荐”问题：给定用户历史学习课程序列，预测其下一门最可能学习的课程。项目使用完整 MOOCCube 数据，不使用削减版样本；数据集本体不上传 GitHub，仓库只保留代码、报告、notebook 和结果图表。

## 技术摘要

完整实验显示，MOOCCube 课程注册序列平均长度仅 3.43，且测试目标强烈集中在头部课程。因此 MC、ItemKNN 和 SASRec 是非常强的基线。当前轻量 KG-SASRec 没有在整体 NDCG@10 上超过 SASRec，但在探索型样本上接近 SASRec，并能提供知识图谱路径解释。这个结果比“强行证明 KG 一定更好”更真实：课程知识图谱有解释和跨领域探索价值，但需要关系去噪、课程级先修建模和阶段自适应融合，才能稳定提升整体推荐精度。

## 研究问题

RQ1：学习行为是否存在探索和深化两类阶段？阶段建模是否改善下一门课程推荐？

RQ2：课程知识图谱能否缓解长尾课程和短历史用户的推荐效果不足？

RQ3：序列行为特征与课程知识图谱融合后，能否在准确性和可解释性上优于单一模型？

## 数据与实验规模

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

## 全部图表索引

README 按报告逻辑嵌入 `results/figures/` 下全部 PNG 图，图表目录如下。

| figure_no | section | filename                         | title                   |
| --- | --- | --- | --- |
| 1         | 数据画像    | dataset_overview_cards.png       | 完整数据实验规模概览              |
| 2         | 数据画像    | user_sequence_lengths.png        | 用户学习序列高度偏短              |
| 3         | 数据画像    | sequence_length_segments.png     | 短历史用户占据主体               |
| 4         | 数据画像    | course_long_tail.png             | 课程交互呈明显头部集中             |
| 5         | 数据画像    | top_courses_by_interactions.png  | Top 课程解释了热门偏置来源         |
| 6         | 数据画像    | category_distribution.png        | 类别覆盖不均衡                 |
| 7         | 数据画像    | enrollment_timeline_monthly.png  | 注册行为横跨多个学期              |
| 8         | 知识图谱    | kg_node_composition.png          | 知识图谱节点由概念主导             |
| 9         | 知识图谱    | kg_relation_composition.png      | 图谱边集中在概念共现和概念层级         |
| 10        | 知识图谱    | course_concept_distribution.png  | 课程概念数差异很大               |
| 11        | 知识图谱    | concept_frequency_top20.png      | 高频泛化概念是 KG 噪声来源         |
| 12        | 方法设计    | method_pipeline.png              | 实验流程从完整数据到分组诊断闭环        |
| 13        | 方法设计    | data_split_protocol.png          | Leave-one-out 划分保证时间顺序  |
| 14        | 方法设计    | stage_gate_mechanism.png         | 阶段门控试图区分探索和深化           |
| 15        | 方法设计    | kg_schema.png                    | 课程知识图谱 schema           |
| 16        | 实验结果    | model_comparison.png             | MC、ItemKNN、SASRec 构成强基线 |
| 17        | 实验结果    | model_metric_heatmap.png         | 多指标热力图显示排序基本一致          |
| 18        | 实验结果    | recall_ndcg_tradeoff.png         | 召回率和排序质量没有明显背离          |
| 19        | 实验结果    | model_gap_vs_sasrec.png          | 相对 SASRec 的差值暴露 KG 融合损失 |
| 20        | 实验结果    | ablation_ndcg.png                | 消融实验显示序列信号仍是主贡献         |
| 21        | 实验结果    | relation_ablation_diagnostic.png | 关系级消融当前无法区分贡献           |
| 22        | 分组诊断    | tail_recall.png                  | 长尾课程几乎无法被命中             |
| 23        | 分组诊断    | tail_user_mix.png                | 测试目标主要落在头部课程            |
| 24        | 分组诊断    | history_length_heatmap.png       | SASRec 在各历史长度组都保持领先     |
| 25        | 分组诊断    | stage_analysis_ndcg.png          | KG 信号只在探索组接近 SASRec     |
| 26        | 分组诊断    | stage_gain_vs_sasrec.png         | 探索组是 KG 融合最接近成功的场景      |
| 27        | 鲁棒性     | kg_weight_sensitivity.png        | KG 权重越高，整体指标越低          |
| 28        | 鲁棒性     | stage_gate_sensitivity.png       | 阶段门控未带来整体提升             |
| 29        | 鲁棒性     | stage_gate_distribution.png      | 动态门控值集中在较窄区间            |
| 30        | 鲁棒性     | efficiency_tradeoff.png          | MC 拥有最高效果/成本比           |
| 31        | 鲁棒性     | training_time_by_model.png       | 训练成本跨度超过三个数量级           |
| 32        | 解释案例    | interpretability_case_cards.png  | 有路径不等于有高质量因果解释          |
| 33        | 解释案例    | attention_heatmap_case.png       | 多案例注意力近似热力图比单行图更可读      |
| 34        | 解释案例    | kg_path_case.png                 | KG 路径图需要同时展示价值与噪声       |

## 一、数据画像：短序列和头部集中决定任务难度

#### 图 1 完整数据实验规模概览

![图 1 完整数据实验规模概览](results/figures/dataset_overview_cards.png)

图注：完整数据包含 199k 用户、706 门课程和 682k 交互，评估样本为 95k 用户。

#### 图 2 用户学习序列高度偏短

![图 2 用户学习序列高度偏短](results/figures/user_sequence_lengths.png)

图注：大部分用户只有很短的课程历史，解释了简单转移模型很强。

#### 图 3 短历史用户占据主体

![图 3 短历史用户占据主体](results/figures/sequence_length_segments.png)

图注：短历史用户占多数，深度序列模型可利用的历史上下文有限。

#### 图 4 课程交互呈明显头部集中

![图 4 课程交互呈明显头部集中](results/figures/course_long_tail.png)

图注：头部课程吸收大量交互，长尾推荐难度高。

#### 图 5 Top 课程解释了热门偏置来源

![图 5 Top 课程解释了热门偏置来源](results/figures/top_courses_by_interactions.png)

图注：热门课程集中在少数高注册课程上，PopRec/MC 因此拥有强基线。

#### 图 6 类别覆盖不均衡

![图 6 类别覆盖不均衡](results/figures/category_distribution.png)

图注：类别既影响 same_category 边，也影响不同主题课程的曝光机会。

#### 图 7 注册行为横跨多个学期

![图 7 注册行为横跨多个学期](results/figures/enrollment_timeline_monthly.png)

图注：时间戳不是随机字段，leave-one-out 划分有时间顺序基础。

## 二、知识图谱诊断：概念丰富但噪声明显

#### 图 8 知识图谱节点由概念主导

![图 8 知识图谱节点由概念主导](results/figures/kg_node_composition.png)

图注：概念数量巨大，提供语义覆盖也带来噪声风险。

#### 图 9 图谱边集中在概念共现和概念层级

![图 9 图谱边集中在概念共现和概念层级](results/figures/kg_relation_composition.png)

图注：课程推荐真正需要的课程级约束边不足。

#### 图 10 课程概念数差异很大

![图 10 课程概念数差异很大](results/figures/course_concept_distribution.png)

图注：概念数量分布提示 KG 需要去噪和归一化。

#### 图 11 高频泛化概念是 KG 噪声来源

![图 11 高频泛化概念是 KG 噪声来源](results/figures/concept_frequency_top20.png)

图注：泛化概念解释了 KG 融合未稳定提升整体精度。

## 三、方法设计：完整数据、时序划分和阶段门控

#### 图 12 实验流程从完整数据到分组诊断闭环

![图 12 实验流程从完整数据到分组诊断闭环](results/figures/method_pipeline.png)

图注：项目不只跑主表，还包含数据、KG、分组、敏感性和解释诊断。

#### 图 13 Leave-one-out 划分保证时间顺序

![图 13 Leave-one-out 划分保证时间顺序](results/figures/data_split_protocol.png)

图注：评估任务是下一门课程预测，而不是随机分类。

#### 图 14 阶段门控试图区分探索和深化

![图 14 阶段门控试图区分探索和深化](results/figures/stage_gate_mechanism.png)

图注：门控设计合理但实验显示当前函数还不够稳定。

#### 图 15 课程知识图谱 schema

![图 15 课程知识图谱 schema](results/figures/kg_schema.png)

图注：图谱提供可解释路径，但关系质量决定融合收益。

## 四、主实验结果：强基线压过轻量 KG 融合

#### 图 16 MC、ItemKNN、SASRec 构成强基线

![图 16 MC、ItemKNN、SASRec 构成强基线](results/figures/model_comparison.png)

图注：KG-SASRec 没有在整体 NDCG@10 上超过 SASRec。

#### 图 17 多指标热力图显示排序基本一致

![图 17 多指标热力图显示排序基本一致](results/figures/model_metric_heatmap.png)

图注：主结论不是单个指标偶然造成。

#### 图 18 召回率和排序质量没有明显背离

![图 18 召回率和排序质量没有明显背离](results/figures/recall_ndcg_tradeoff.png)

图注：KG-SASRec 在 Recall@10 接近 SR-GNN，但排序质量低于 SASRec。

#### 图 19 相对 SASRec 的差值暴露 KG 融合损失

![图 19 相对 SASRec 的差值暴露 KG 融合损失](results/figures/model_gap_vs_sasrec.png)

图注：知识图谱信号在当前融合方式下拉低整体排序指标。

#### 图 20 消融实验显示序列信号仍是主贡献

![图 20 消融实验显示序列信号仍是主贡献](results/figures/ablation_ndcg.png)

图注：KG 模块没有稳定提升整体指标，是论文需要正视的负结果。

#### 图 21 关系级消融当前无法区分贡献

![图 21 关系级消融当前无法区分贡献](results/figures/relation_ablation_diagnostic.png)

图注：这是实现和方法设计的真实局限，应在报告中说明。

主模型对比表：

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

## 五、分组诊断：长尾、短历史和学习阶段

#### 图 22 长尾课程几乎无法被命中

![图 22 长尾课程几乎无法被命中](results/figures/tail_recall.png)

图注：知识图谱未能缓解长尾命中问题。

#### 图 23 测试目标主要落在头部课程

![图 23 测试目标主要落在头部课程](results/figures/tail_user_mix.png)

图注：整体指标对长尾改善不敏感，需要单独分组报告。

#### 图 24 SASRec 在各历史长度组都保持领先

![图 24 SASRec 在各历史长度组都保持领先](results/figures/history_length_heatmap.png)

图注：当前 KG 融合没有解决短历史用户问题。

#### 图 25 KG 信号只在探索组接近 SASRec

![图 25 KG 信号只在探索组接近 SASRec](results/figures/stage_analysis_ndcg.png)

图注：KG-SASRec 对探索型样本略有价值，但深化阶段被 SASRec 拉开。

#### 图 26 探索组是 KG 融合最接近成功的场景

![图 26 探索组是 KG 融合最接近成功的场景](results/figures/stage_gain_vs_sasrec.png)

图注：后续应在探索阶段增强 KG，在深化阶段回退到序列模型。

## 六、鲁棒性与效率：KG 权重、门控和训练成本

#### 图 27 KG 权重越高，整体指标越低

![图 27 KG 权重越高，整体指标越低](results/figures/kg_weight_sensitivity.png)

图注：当前 KG 信号应被谨慎使用，不能简单加权增强。

#### 图 28 阶段门控未带来整体提升

![图 28 阶段门控未带来整体提升](results/figures/stage_gate_sensitivity.png)

图注：当前阶段门控是一个待改进模块，而非已验证增益。

#### 图 29 动态门控值集中在较窄区间

![图 29 动态门控值集中在较窄区间](results/figures/stage_gate_distribution.png)

图注：门控没有拉开足够差异，是效果不佳的原因之一。

#### 图 30 MC 拥有最高效果/成本比

![图 30 MC 拥有最高效果/成本比](results/figures/efficiency_tradeoff.png)

图注：课程项目应把简单模型作为强基线，而不能只堆复杂模型。

#### 图 31 训练成本跨度超过三个数量级

![图 31 训练成本跨度超过三个数量级](results/figures/training_time_by_model.png)

图注：效率分析是课程项目中选择可复现方案的重要依据。

KG 权重敏感性：

| Parameter  | Value | Recall@10          | NDCG@10            | Observation                                                     |
| --- | --- | --- | --- | --- |
| kg_alpha   | 0.0   | 0.3066346687905432 | 0.1726441640490917 | Higher values rely more on knowledge graph signals.             |
| kg_alpha   | 0.1   | 0.3048007293839012 | 0.1610794379737448 | Higher values rely more on knowledge graph signals.             |
| kg_alpha   | 0.3   | 0.2741687014661035 | 0.1383865272732408 | Higher values rely more on knowledge graph signals.             |
| kg_alpha   | 0.5   | 0.2482210787755572 | 0.1270349878948497 | Higher values rely more on knowledge graph signals.             |
| kg_alpha   | 0.7   | 0.236682979994341  | 0.1221348869778134 | Higher values rely more on knowledge graph signals.             |
| kg_alpha   | 1.0   | 0.227209373002316  | 0.118575975510482  | Higher values rely more on knowledge graph signals.             |
| stage_gate | False | 0.2666757490332519 | 0.1344566032829929 | Dynamic gate distinguishes exploration and deepening histories. |
| stage_gate | True  | 0.2595810234429854 | 0.1315082094050219 | Dynamic gate distinguishes exploration and deepening histories. |

## 七、可解释性案例：路径能解释，也暴露噪声

#### 图 32 有路径不等于有高质量因果解释

![图 32 有路径不等于有高质量因果解释](results/figures/interpretability_case_cards.png)

图注：当前解释能给出线索，但共享概念质量参差不齐。

#### 图 33 多案例注意力近似热力图比单行图更可读

![图 33 多案例注意力近似热力图比单行图更可读](results/figures/attention_heatmap_case.png)

图注：部分命中依赖极弱的概念重合，解释质量需要人工审查。

#### 图 34 KG 路径图需要同时展示价值与噪声

![图 34 KG 路径图需要同时展示价值与噪声](results/figures/kg_path_case.png)

图注：解释路径可读性提高后，更容易发现共享概念泛化问题。

## 关键结论

1. MC、ItemKNN、SASRec 是完整 MOOCCube 上的强基线，不能把它们当作形式对照。
2. 轻量 KG-SASRec 当前没有整体超过 SASRec，主要原因是图谱中泛化概念过多、课程级先修边少、阶段门控区分度不足。
3. KG 在探索型样本和可解释路径上仍有价值，后续应做概念去噪、关系加权和阶段自适应回退。
4. 分组图表比单一主表更重要：长尾课程和短历史用户几乎没有被 KG 解决，必须作为局限写入报告。

## 交付文件

| 文件 | 内容 |
| --- | --- |
| `docs/final_report.md` | 中文正式报告，含全部图表和实验解释 |
| `docs/final_report.html` | 静态 HTML 报告，便于浏览 |
| `notebooks/01_data_preprocessing.ipynb` | 数据预处理、完整数据统计与数据画像 |
| `notebooks/02_kg_construction.ipynb` | 知识图谱构建与 KG 诊断 |
| `notebooks/03_baselines.ipynb` | 基线模型与主实验对比 |
| `notebooks/04_kg_sasrec.ipynb` | KG-SASRec 方法、消融与门控 |
| `notebooks/05_experiments.ipynb` | 长尾、历史长度、阶段、敏感性和效率实验 |
| `notebooks/06_visualization.ipynb` | 图表目录、全部图表复现与视觉 QA |
| `results/tables/` | 所有实验表和派生分析表 |
| `results/figures/` | README/报告嵌入的全部 PNG 图 |
| `results/figures_svg/` | 同步导出的 SVG 矢量图 |

## 复现命令

```bash
pip install -r requirements.txt
pip install -e .

# 若需要重跑完整实验，数据集目录中应包含 MOOCCube.zip 或解压后的 MOOCCube
python scripts/run_experiments.py --mooccube-raw data/raw --output-dir results --seed 2026 --hidden-dim 64 --max-seq-len 50 --gru-epochs 3 --sasrec-epochs 3 --kg-alpha 0.35

# 不重训模型，仅从完整数据缓存和结果表重建图表、报告和 notebooks
python scripts/rebuild_report_assets.py --data-dir data/processed/mooccube_full --results-dir results
python scripts/render_report_docs.py --results-dir results
python scripts/create_course_notebooks.py --results-dir results --output-dir notebooks
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

数据集和 `data/raw/`、`data/processed/` 不进入 GitHub；结果图表、报告和 notebooks 已保留在仓库中。
