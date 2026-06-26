# 面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱

本项目为《智能商务》课程问题驱动类论文项目。项目围绕知识付费与 MOOC 平台中的“下一门课程推荐”问题展开，使用完整 MOOCCube 数据集，构建课程知识图谱，并比较传统推荐、序列推荐、图推荐和知识图谱增强序列推荐方法。

本 README 按课程论文逻辑展开，而不是只介绍仓库结构。完整论文正文见 `docs/final_report.md`，Notebook 导出文件见 `notebooks/`。

## 摘要

知识付费和在线课程平台课程数量快速增长，用户面对大量课程时容易出现选择困难。与普通商品推荐相比，课程推荐具有更强的学习路径依赖：用户通常会先学习基础课程，再学习进阶课程；同时，课程之间还存在知识点重合、同一教师、同一学校/机构、先修依赖等结构化关系。仅依赖热门度或共现关系的推荐方法难以刻画这种学习过程，仅依赖序列模型又可能忽略课程知识结构。

本文以 MOOCCube 为实验数据，研究“给定用户历史学习课程序列，预测其下一门课程”的 Top-K 推荐任务。项目构建了包含课程、知识点、教师和类别节点的课程知识图谱，并实现 PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG 与 KG-SASRec 等模型。实验包括主模型对比、消融实验、长尾课程分析、用户历史长度分析、学习阶段分析、KG 权重敏感性分析、效率分析和可解释性案例分析。

完整数据实验显示：在当前轻量实现和 MOOCCube 的课程注册序列上，MC、ItemKNN 和 SASRec 的整体指标高于 KG-SASRec；KG-SASRec 在探索型样本上相较 SASRec 有小幅改善，但在深化型样本和整体平均上受到知识点噪声、热门课程偏置与融合权重影响。该结果说明课程知识图谱确实提供了可解释信号，但简单线性融合不足以保证整体精度提升，未来需要更强的关系去噪、课程级先修建模和多行为信号融合。

## 1. 研究背景与问题动机

知识付费平台和 MOOC 平台聚合了大量职业技能、学术进修和兴趣培养课程。用户在平台上并不是随机消费内容，而是沿着一定的学习路径逐步推进。例如，学习 Python 之后可能继续学习数据结构、机器学习或数据分析；学习摄影入门之后可能继续学习人像摄影或后期修图。这种“学习序列”不同于普通商品点击序列，因为它同时受到兴趣、能力、先修知识和阶段目标的影响。

本项目关注两个核心特征：

第一，学习行为具有序列性和阶段性。用户有时会探索新领域，有时会在已有领域深化技能。推荐模型需要区分这两类学习阶段。

第二，课程之间具有结构化知识关系。课程可通过共享知识点、同一教师、同一学校/机构、同主题类别、概念先修关系等方式连接成课程知识图谱。知识图谱有助于补充低频课程和短历史用户的语义信息。

## 2. 研究问题

本文围绕以下三个问题展开。

RQ1：学习行为中是否存在“探索”和“深化”两类阶段？学习阶段建模是否能改善下一门课程推荐？

RQ2：课程知识图谱能否缓解长尾课程和短历史用户推荐效果不足？

RQ3：序列行为特征与课程知识图谱特征融合后，能否在准确性和可解释性上优于单一模型？

## 3. 数据集与任务定义

本项目使用完整 MOOCCube 数据集。数据来自清华大学知识工程实验室公开资源：

- MOOCCube: <https://github.com/thukg/MOOCCube>
- 数据文件本身不上传 GitHub，按课程要求只注明来源。

本次实验解析的完整数据规模如下。

| 指标 | 数值 |
| --- | ---: |
| 用户数 | 199,199 |
| 课程数 | 706 |
| 用户-课程交互数 | 682,753 |
| 可构造 leave-one-out 评估的用户数 | 95,423 |
| 知识图谱边数 | 511,172 |
| 平均序列长度 | 3.4275 |
| 稀疏度 | 0.995145 |

推荐任务定义为：给定用户历史课程序列 `S_u=[c_1,c_2,...,c_t]`，预测用户下一门最可能学习的课程 `c_{t+1}`，并输出 Top-K 推荐列表。数据划分采用推荐系统常见的 leave-one-out 策略：

- Train：每个用户除最后两门课程外的历史序列；
- Validation：每个用户倒数第二门课程；
- Test：每个用户最后一门课程。

少于 3 门课程的用户无法构造 train/validation/test，因此只进入数据统计，不进入下一门课程预测评估。项目没有对用户或课程做抽样。

## 4. 课程知识图谱构建

知识图谱包含四类主要节点：

| 节点类型 | 含义 |
| --- | --- |
| Course | 课程 |
| Concept | 知识点 |
| Teacher | 教师 |
| Category | 课程类别/学校机构标签 |

主要关系包括：

| 关系 | 边数 |
| --- | ---: |
| concept_cooccur | 264,342 |
| concept_parent | 114,475 |
| same_category | 75,592 |
| has_concept | 53,708 |
| concept_prerequisite | 905 |
| same_teacher | 738 |
| has_category | 706 |
| taught_by | 706 |

图谱构建代码会从 `course.json`、`user.json`、`course-concept.json`、`teacher-course.json`、`school-course.json`、`prerequisite-dependency.json` 等官方文件中解析课程、用户序列和关系。

## 5. 方法设计

项目实现了 KG-SASRec 的轻量可复现版本。模型由三部分组成：

1. 序列编码器：使用 SASRec 编码用户历史课程序列。
2. 知识图谱编码器：使用课程图谱邻居关系计算课程图谱得分。
3. 学习阶段融合模块：根据历史课程与当前课程知识点重合度，动态调整序列信号和图谱信号的权重。

学习阶段中，探索度越高，说明用户近期课程与过去知识点差异更大；深化度越高，说明用户继续沿着已有知识路径学习。融合得分形式为：

```text
score(u, i) = (1 - alpha_u) * score_seq(u, i) + alpha_u * score_kg(u, i)
```

其中 `alpha_u` 由学习阶段门控动态决定。为保证课程项目在本地 CPU 环境下可复现，深度序列模型对每个可评估用户构造一个 next-item 训练样本，不展开所有历史前缀；完整用户集合、课程集合和全候选排序评估不削减。

## 6. 实验设计

本项目完成以下目标实验。

| 实验 | 输出文件 |
| --- | --- |
| 数据统计与可视化 | `results/tables/dataset_stats.csv`, `results/figures/user_sequence_lengths.png`, `results/figures/course_long_tail.png` |
| 知识图谱统计与 schema | `results/tables/kg_stats.csv`, `results/figures/kg_schema.png` |
| 主模型对比 | `results/tables/main_comparison.csv`, `results/figures/model_comparison.png` |
| 消融实验 | `results/tables/ablation.csv`, `results/figures/ablation_ndcg.png` |
| 长尾课程实验 | `results/tables/tail_analysis.csv`, `results/figures/tail_recall.png` |
| 用户历史长度实验 | `results/tables/history_length_analysis.csv` |
| 学习阶段实验 | `results/tables/stage_analysis.csv`, `results/figures/stage_gate_distribution.png` |
| KG 权重敏感性 | `results/tables/sensitivity.csv`, `results/figures/kg_weight_sensitivity.png` |
| 效率与资源消耗 | `results/tables/efficiency.csv`, `results/figures/efficiency_tradeoff.png` |
| 可解释性案例 | `results/tables/interpretability_cases.csv`, `results/figures/attention_heatmap_case.png`, `results/figures/kg_path_case.png` |

## 7. 主要实验结果

### 7.1 全部论文图表

以下图片全部来自完整 MOOCCube 实验输出目录 `results/figures/`，README 中按论文叙述顺序完整嵌入，便于直接作为课程报告阅读。

#### 图 1 用户序列长度分布

![用户序列长度分布](results/figures/user_sequence_lengths.png)

该图说明 MOOCCube 用户课程序列整体偏短，短序列用户占比较高，这也是 MC、ItemKNN 等局部转移模型表现较强的重要原因。

#### 图 2 课程长尾分布

![课程长尾分布](results/figures/course_long_tail.png)

该图显示课程注册次数存在明显头部集中现象。长尾课程样本少，使得长尾推荐成为本任务的核心难点之一。

#### 图 3 课程类别分布

![课程类别分布](results/figures/category_distribution.png)

类别分布图展示了课程主题/机构标签的集中程度。知识图谱中的 `same_category` 边即由这些类别信息生成。

#### 图 4 课程知识图谱 schema

![课程知识图谱 schema](results/figures/kg_schema.png)

该图展示课程、知识点、教师和类别之间的主要关系，是 KG-SASRec 中图谱信号的来源。

#### 图 5 主模型对比

![主模型对比](results/figures/model_comparison.png)

主模型对比图展示各模型在 Recall@10、NDCG@10 和 MRR 上的表现。完整数据上 MC、ItemKNN 和 SASRec 构成强基线。

#### 图 6 消融实验

![消融实验](results/figures/ablation_ndcg.png)

消融图表明，当前轻量 KG 融合未能稳定提升整体 NDCG，去除 KG 后的 SASRec 反而更强。

#### 图 7 长尾课程 Recall

![长尾课程 Recall](results/figures/tail_recall.png)

长尾分析显示，Middle/Tail 课程的命中率普遍较低，说明推荐结果仍然受头部课程强烈影响。

#### 图 8 学习阶段门控分布

![学习阶段门控分布](results/figures/stage_gate_distribution.png)

该图展示不同用户样本的 KG 融合权重分布，用于分析探索型和深化型学习阶段的差异。

#### 图 9 KG 权重敏感性

![KG 权重敏感性](results/figures/kg_weight_sensitivity.png)

敏感性曲线显示 KG 权重越高，整体 NDCG@10 越低，说明当前 KG 信号需要更精细的去噪和关系选择。

#### 图 10 效率与效果权衡

![效率与效果权衡](results/figures/efficiency_tradeoff.png)

效率图展示各模型训练时间与 NDCG@10 的关系，MC 在本数据上具有很高的效果/成本比。

#### 图 11 注意力热力图案例

![注意力热力图案例](results/figures/attention_heatmap_case.png)

注意力热力图用于观察 SASRec/KG-SASRec 对历史课程位置的关注程度。

#### 图 12 知识图谱路径案例

![知识图谱路径案例](results/figures/kg_path_case.png)

路径图展示历史课程、推荐课程和共享知识点之间的连接，体现知识图谱在推荐解释方面的价值。

### 7.2 主模型对比表

主模型对比结果如下。

| Model | Recall@10 | NDCG@10 | MRR |
| --- | ---: | ---: | ---: |
| MC | 0.335003 | 0.186380 | 0.158952 |
| ItemKNN | 0.320772 | 0.180025 | 0.153905 |
| SASRec | 0.306635 | 0.172644 | 0.148567 |
| SR-GNN | 0.258156 | 0.133862 | 0.111922 |
| KG-SASRec | 0.259581 | 0.131508 | 0.110038 |
| GRU4Rec | 0.230081 | 0.120658 | 0.102954 |
| PopRec | 0.227608 | 0.118695 | 0.100747 |
| LightGCN-KG | 0.227209 | 0.118576 | 0.100683 |

结果表明，MOOCCube 的课程注册序列较短，平均序列长度仅为 3.43，MC 和 ItemKNN 这类基于局部转移与共现的模型表现很强。SASRec 作为深度序列模型也有较好表现。KG-SASRec 未在整体指标上超过 SASRec，说明简单课程知识图谱融合在完整 MOOCCube 上并非自动带来精度收益。

学习阶段实验显示：

| Model | Explore NDCG@10 | Mixed NDCG@10 | Deepen NDCG@10 |
| --- | ---: | ---: | ---: |
| GRU4Rec | 0.067524 | 0.092426 | 0.198410 |
| SASRec | 0.064243 | 0.137562 | 0.310011 |
| KG-SASRec | 0.067493 | 0.108394 | 0.214892 |

KG-SASRec 在探索型样本上的 NDCG@10 略高于 SASRec，但在混合型和深化型样本上低于 SASRec。这说明 KG 信号更可能帮助用户跳转到新领域，但当前融合方式会削弱强序列模式。

敏感性分析显示，当 KG 权重从 0 增加到 1 时，NDCG@10 从 0.172644 下降到 0.118576，说明当前课程知识图谱信号噪声较大，不能简单提高 KG 权重。阶段门控相比固定权重也没有带来整体提升，后续需要更细粒度的关系选择和先修路径建模。

## 8. 结论与局限

本项目完成了完整 MOOCCube 数据上的课程推荐实验，并系统比较了传统推荐、序列推荐、图推荐和知识图谱增强推荐方法。实验结论并非简单证明 KG-SASRec 全面优于所有基线，而是揭示了在线课程推荐中的真实挑战：

1. 在短序列、强热门偏置场景下，MC、ItemKNN 和 SASRec 是非常强的基线。
2. 课程知识图谱能提供解释路径和探索型推荐信号，但轻量线性融合不足以保证整体精度提升。
3. 当前 KG 中大量知识点来自视频字幕和概念抽取，可能存在噪声；课程级先修关系较少，导致图谱对下一门课程预测的直接约束不足。
4. 后续可引入视频观看、练习成绩、学习完成度、课程文本编码和更严格的课程级先修关系，从而提升 KG-SASRec 的有效性。

## 9. Notebook 与报告文件

本项目不再只提供一个总 notebook，而是按课程实验流程拆分为 6 个 notebook：

| Notebook | 内容 |
| --- | --- |
| `notebooks/01_data_preprocessing.ipynb` | 数据来源、字段、完整数据统计、序列长度和长尾分布 |
| `notebooks/02_kg_construction.ipynb` | 知识图谱构建、节点边统计、KG schema |
| `notebooks/03_baselines.ipynb` | PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG 主对比 |
| `notebooks/04_kg_sasrec.ipynb` | KG-SASRec 方法、消融实验、学习阶段门控 |
| `notebooks/05_experiments.ipynb` | 长尾、历史长度、学习阶段、敏感性、效率实验 |
| `notebooks/06_visualization.ipynb` | 所有论文图表与可解释性案例 |

完整中文论文报告见：

```text
docs/final_report.md
```

## 10. 复现命令

数据集不进入 GitHub。将完整 `MOOCCube.zip` 放在本地某个目录后运行：

```bash
pip install -r requirements.txt
pip install -e .

python scripts/run_experiments.py --mooccube-raw /path/to/mooccube_parent_dir --output-dir results
python scripts/create_course_notebooks.py --results-dir results
```

如果只需要查看已经生成的结果，直接打开 `results/`、`docs/final_report.md` 和 `notebooks/` 即可。
