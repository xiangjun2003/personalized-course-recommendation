#!/usr/bin/env python3
"""Render README and course report documents from generated tables/figures."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import pandas as pd


TITLE = "面向知识付费平台的个性化课程推荐研究：融合学习阶段感知序列建模与课程知识图谱"


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def md_table(df: pd.DataFrame, cols=None, max_rows=None) -> str:
    if cols is not None:
        df = df[cols]
    if max_rows is not None:
        df = df.head(max_rows)
    df = df.copy()
    df = df.fillna("")
    headers = [str(col) for col in df.columns]
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    widths = [
        max([len(headers[i])] + [len(row[i]) for row in rows])
        for i in range(len(headers))
    ]
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + body)


def figure_block(row: pd.Series, prefix: str, include_takeaway: bool = True) -> str:
    text = [
        f"#### 图 {int(row.figure_no)} {row.title}",
        "",
        f"![图 {int(row.figure_no)} {row.title}]({prefix}{row.filename})",
    ]
    if include_takeaway:
        text.extend(["", f"图注：{row.takeaway}"])
    return "\n".join(text)


def section_figures(catalog: pd.DataFrame, section: str, prefix: str) -> str:
    rows = catalog[catalog["section"] == section]
    return "\n\n".join(figure_block(row, prefix) for _, row in rows.iterrows())


def format_main_results(main: pd.DataFrame) -> pd.DataFrame:
    cols = ["Model", "Recall@10", "NDCG@10", "MRR"]
    out = main[cols].copy()
    for col in cols[1:]:
        out[col] = out[col].map(lambda x: f"{x:.6f}")
    return out


def build_readme(results_dir: Path) -> str:
    tables = results_dir / "tables"
    catalog = read_table(tables / "chart_catalog.csv")
    pngs = {p.name for p in (results_dir / "figures").glob("*.png")}
    missing = pngs - set(catalog["filename"])
    if missing:
        raise SystemExit(f"Figures missing from chart catalog: {sorted(missing)}")

    stats = read_table(tables / "dataset_stats.csv")
    main = read_table(tables / "main_comparison.csv")
    ablation = read_table(tables / "ablation.csv")
    sensitivity = read_table(tables / "sensitivity.csv")
    chart_table = catalog[["figure_no", "section", "filename", "title"]].copy()

    return f"""# {TITLE}

本项目是《智能商务》课程问题驱动类论文项目。研究对象是知识付费/MOOC 平台中的“下一门课程推荐”问题：给定用户历史学习课程序列，预测其下一门最可能学习的课程。项目使用完整 MOOCCube 数据，不使用削减版样本；数据集本体不上传 GitHub，仓库只保留代码、报告、notebook 和结果图表。

## 技术摘要

完整实验显示，MOOCCube 课程注册序列平均长度仅 3.43，且测试目标强烈集中在头部课程。因此 MC、ItemKNN 和 SASRec 是非常强的基线。当前轻量 KG-SASRec 没有在整体 NDCG@10 上超过 SASRec，但在探索型样本上接近 SASRec，并能提供知识图谱路径解释。这个结果比“强行证明 KG 一定更好”更真实：课程知识图谱有解释和跨领域探索价值，但需要关系去噪、课程级先修建模和阶段自适应融合，才能稳定提升整体推荐精度。

## 研究问题

RQ1：学习行为是否存在探索和深化两类阶段？阶段建模是否改善下一门课程推荐？

RQ2：课程知识图谱能否缓解长尾课程和短历史用户的推荐效果不足？

RQ3：序列行为特征与课程知识图谱融合后，能否在准确性和可解释性上优于单一模型？

## 数据与实验规模

{md_table(stats)}

## 全部图表索引

README 按报告逻辑嵌入 `results/figures/` 下全部 PNG 图，图表目录如下。

{md_table(chart_table)}

## 一、数据画像：短序列和头部集中决定任务难度

{section_figures(catalog, "数据画像", "results/figures/")}

## 二、知识图谱诊断：概念丰富但噪声明显

{section_figures(catalog, "知识图谱", "results/figures/")}

## 三、方法设计：完整数据、时序划分和阶段门控

{section_figures(catalog, "方法设计", "results/figures/")}

## 四、主实验结果：强基线压过轻量 KG 融合

{section_figures(catalog, "实验结果", "results/figures/")}

主模型对比表：

{md_table(format_main_results(main))}

## 五、分组诊断：长尾、短历史和学习阶段

{section_figures(catalog, "分组诊断", "results/figures/")}

## 六、鲁棒性与效率：KG 权重、门控和训练成本

{section_figures(catalog, "鲁棒性", "results/figures/")}

KG 权重敏感性：

{md_table(sensitivity)}

## 七、可解释性案例：路径能解释，也暴露噪声

{section_figures(catalog, "解释案例", "results/figures/")}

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
"""


def build_final_report(results_dir: Path) -> str:
    tables = results_dir / "tables"
    catalog = read_table(tables / "chart_catalog.csv")
    stats = read_table(tables / "dataset_stats.csv")
    kg = read_table(tables / "kg_stats.csv")
    main = read_table(tables / "main_comparison.csv")
    ablation = read_table(tables / "ablation.csv")
    tail = read_table(tables / "tail_analysis.csv")
    history = read_table(tables / "history_length_analysis.csv")
    stage = read_table(tables / "stage_analysis.csv")
    efficiency = read_table(tables / "efficiency.csv")

    return f"""# {TITLE}

## 技术摘要

本文使用完整 MOOCCube 数据集研究在线课程下一门推荐问题。实验没有抽样用户或课程，采用 leave-one-out 划分，对 95,423 名可评估用户进行全候选课程排序评估。主要结论是：在该数据集平均序列长度仅 3.43、目标课程高度头部集中的条件下，MC、ItemKNN 和 SASRec 是强基线；当前轻量 KG-SASRec 没有在整体指标上超过 SASRec，但在探索型样本上接近 SASRec，并提供可解释路径。负结果说明课程知识图谱不是简单加权即可提升推荐精度，真正有效的方案需要概念去噪、关系类型建模和阶段自适应融合。

## 1. 关键发现与视觉证据

{section_figures(catalog, "数据画像", "../results/figures/")}

{section_figures(catalog, "知识图谱", "../results/figures/")}

{section_figures(catalog, "实验结果", "../results/figures/")}

{section_figures(catalog, "分组诊断", "../results/figures/")}

{section_figures(catalog, "鲁棒性", "../results/figures/")}

{section_figures(catalog, "解释案例", "../results/figures/")}

## 2. 研究范围、数据和指标定义

推荐任务定义为：给定用户历史课程序列 `S_u=[c_1,c_2,...,c_t]`，预测其下一门课程 `c_{{t+1}}`，输出 Top-K 推荐列表。实验采用全候选排序，不使用负采样评估。指标包括 Recall@5/10/20、NDCG@5/10/20 和 MRR。

完整数据统计：

{md_table(stats)}

KG 统计：

{md_table(kg)}

数据划分采用 leave-one-out：最后一门课程作为测试目标，倒数第二门课程作为验证目标，其余课程作为训练历史。少于 3 门课程的用户无法构造完整 train/validation/test，因此只进入数据画像，不进入下一门预测评估。

## 3. 方法和实验设计

{section_figures(catalog, "方法设计", "../results/figures/")}

基线模型包括 PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG。KG-SASRec 使用 SASRec 序列分数、LightGCN-KG 图谱分数和学习阶段门控进行线性融合：

```text
score(u, i) = (1 - alpha_u) * score_seq(u, i) + alpha_u * score_kg(u, i)
```

其中 `alpha_u` 由历史课程与当前课程知识点重合度近似决定。探索阶段提高 KG 权重，深化阶段回退到序列信号。

## 4. 主实验结果

主模型对比：

{md_table(format_main_results(main))}

结果显示 MC 的 NDCG@10 为 0.186380，ItemKNN 为 0.180025，SASRec 为 0.172644，均高于 KG-SASRec 的 0.131508。该结果说明短序列课程注册数据中，一阶转移和共现关系已经非常强；当前 KG 融合没有提供足够干净的增量信号。

## 5. 消融、分组和鲁棒性

消融实验：

{md_table(ablation[["Variant", "Recall@10", "NDCG@10", "MRR", "RelativeDrop"]])}

长尾课程分析：

{md_table(tail)}

历史长度分析：

{md_table(history)}

学习阶段分析：

{md_table(stage)}

效率分析：

{md_table(efficiency[["Model", "TrainTimeSec", "Params", "Recall@10", "NDCG@10"]])}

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
"""


def build_html(markdown: str, results_dir: Path) -> str:
    lines: list[str] = []
    table_lines: list[str] = []
    code_lines: list[str] = []
    in_code = False

    def flush_table() -> None:
        nonlocal table_lines
        if not table_lines:
            return
        rows = []
        for raw in table_lines:
            cells = [cell.strip() for cell in raw.strip().strip("|").split("|")]
            if all(set(cell) <= {"-"} for cell in cells):
                continue
            rows.append(cells)
        if rows:
            header = rows[0]
            body = rows[1:]
            lines.append("<table><thead><tr>" + "".join(f"<th>{escape(cell)}</th>" for cell in header) + "</tr></thead><tbody>")
            for row in body:
                lines.append("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>")
            lines.append("</tbody></table>")
        table_lines = []

    for line in markdown.splitlines():
        if in_code:
            if line.startswith("```"):
                lines.append("<pre><code>" + escape("\n".join(code_lines)) + "</code></pre>")
                code_lines = []
                in_code = False
            else:
                code_lines.append(line)
            continue
        if line.startswith("```"):
            flush_table()
            in_code = True
            code_lines = []
            continue
        if line.startswith("|"):
            table_lines.append(line)
            continue
        flush_table()
        if line.startswith("# "):
            lines.append(f"<h1>{escape(line[2:])}</h1>")
        elif line.startswith("## "):
            lines.append(f"<h2>{escape(line[3:])}</h2>")
        elif line.startswith("#### "):
            lines.append(f"<h4>{escape(line[5:])}</h4>")
        elif line.startswith("!["):
            alt = line.split("](", 1)[0][2:]
            src = line.split("](", 1)[1].rstrip(")")
            lines.append(f'<figure><img src="{escape(src)}" alt="{escape(alt)}"><figcaption>{escape(alt)}</figcaption></figure>')
        elif line.strip() == "":
            lines.append("")
        elif line.strip()[0:2] in {"1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9."}:
            lines.append(f"<p>{escape(line)}</p>")
        else:
            lines.append(f"<p>{escape(line)}</p>")
    flush_table()
    body = "\n".join(lines)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(TITLE)}</title>
  <style>
    body {{ margin: 0; background: #f7f8fb; color: #1f2430; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", Arial, sans-serif; line-height: 1.65; }}
    main {{ max-width: 1040px; margin: 0 auto; padding: 40px 24px 80px; background: #fff; }}
    h1 {{ font-size: 30px; line-height: 1.25; margin: 0 0 24px; }}
    h2 {{ font-size: 22px; margin: 42px 0 16px; border-top: 1px solid #e6e8f0; padding-top: 28px; }}
    h4 {{ font-size: 16px; margin: 28px 0 10px; }}
    p {{ margin: 10px 0; }}
    figure {{ margin: 18px 0 30px; }}
    img {{ width: 100%; height: auto; border: 1px solid #e6e8f0; background: #fcfcfd; }}
    figcaption {{ color: #6f768a; font-size: 13px; margin-top: 6px; }}
    pre {{ white-space: pre-wrap; overflow-x: auto; background: #f4f5f7; padding: 10px 12px; border-radius: 6px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 14px 0 22px; font-size: 14px; }}
    th, td {{ border: 1px solid #e6e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f4f5f7; }}
  </style>
</head>
<body><main>
{body}
</main></body>
</html>
"""


def build_requirements_alignment() -> str:
    return """# 课程提交要求对齐清单

| 课程要求 | 当前仓库对应内容 | 状态 |
| --- | --- | --- |
| 问题驱动类论文结构 | `README.md`, `docs/final_report.md`, `docs/final_report.html` | 已完成 |
| 数据来源注明 | `README.md`, `data/README.md`, `docs/final_report.md` | 已完成 |
| 使用完整数据 | `results/logs/run_manifest.json`, `results/tables/dataset_stats.csv` | 已完成，未抽样用户或课程 |
| Notebook 导出文件，含输出结果 | `notebooks/01_data_preprocessing.ipynb` 至 `notebooks/06_visualization.ipynb` | 已完成 |
| 基准模型比较 | `results/tables/main_comparison.csv`, `results/figures/model_comparison.png` | 已完成 |
| 消融实验 | `results/tables/ablation.csv`, `results/figures/ablation_ndcg.png` | 已完成 |
| 长尾、短历史、学习阶段分析 | `results/tables/tail_analysis.csv`, `history_length_analysis.csv`, `stage_analysis.csv` | 已完成 |
| 敏感性与效率分析 | `results/tables/sensitivity.csv`, `efficiency.csv` | 已完成 |
| 可解释性分析 | `results/tables/interpretability_cases_enriched.csv`, `results/figures/*case*.png` | 已完成 |
| 图表质量 | `results/tables/chart_catalog.csv`, `results/figures/*.png`, `results/figures_svg/*.svg` | 已完成，34 张中文图 |
| 小组贡献表 | `docs/contribution_and_challenge_records.md` | 已准备，最终比例需小组确认 |
| 数据集不推送 | `.gitignore` 忽略 `data/raw/`, `data/processed/` | 已落实 |
| 结果推送 GitHub | GitHub `xiangjun2003/personalized-course-recommendation` | 已完成，`main` 已推送 |
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    readme = build_readme(args.results_dir)
    report = build_final_report(args.results_dir)
    Path("README.md").write_text(readme, encoding="utf-8")
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    (docs / "final_report.md").write_text(report, encoding="utf-8")
    (docs / "final_report.html").write_text(build_html(report, args.results_dir), encoding="utf-8")
    (docs / "requirements_alignment.md").write_text(build_requirements_alignment(), encoding="utf-8")
    (docs / "project_report_draft.md").write_text(
        "# 项目报告草稿已归档\n\n正式报告已更新至 `docs/final_report.md`，HTML 版本为 `docs/final_report.html`。本文件仅保留为旧文件路径兼容，不再作为提交正文。\n",
        encoding="utf-8",
    )
    print("Rendered README.md, docs/final_report.md, docs/final_report.html, and docs/requirements_alignment.md")


if __name__ == "__main__":
    main()
