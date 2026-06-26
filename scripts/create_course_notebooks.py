"""Create executed-facing course-project notebooks from generated results.

The heavy experiment runner writes durable CSV/PNG outputs under ``results/``.
These notebooks are intentionally lightweight: they read the saved full-data
results, display tables/figures, and document each experiment stage for course
submission without rerunning model training.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path


def new_cell(cell_type: str, source: str) -> dict:
    cell = {
        "cell_type": cell_type,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def md(source: str) -> dict:
    return new_cell("markdown", source.strip() + "\n")


def code(source: str) -> dict:
    return new_cell("code", source.strip() + "\n")


SETUP = r"""
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if not (ROOT / "results").exists() and (ROOT.parent / "results").exists():
    ROOT = ROOT.parent

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"
LOGS = RESULTS / "logs"

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)

with open(LOGS / "run_manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)

CATALOG = pd.read_csv(TABLES / "chart_catalog.csv")

def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)

def show_table(name: str, n=None):
    df = table(name)
    display(df if n is None else df.head(n))
    return df

def show_fig(name: str):
    display(Image(filename=str(FIGS / name)))

def show_section(section: str):
    part = CATALOG[CATALOG["section"] == section]
    for _, row in part.iterrows():
        display(Markdown(f"### 图 {int(row.figure_no)} {row.title}"))
        display(Markdown(str(row.takeaway)))
        display(Image(filename=str(FIGS / row.filename)))
"""


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=2), encoding="utf-8")


def build_notebooks(output_dir: Path) -> None:
    notebooks = {
        "01_data_preprocessing.ipynb": [
            md("# 01 数据预处理与完整数据统计\n\n本 notebook 对 MOOCCube 完整数据的规模、序列分布、课程长尾、类别和时间分布进行复核。实验结果来自完整数据运行输出，不使用削减版样本。"),
            code(SETUP),
            md("## 运行配置与完整数据声明\n\n`run_manifest.json` 记录了本次实验的完整数据来源、可评估用户规模和模型训练参数。"),
            code("manifest"),
            md("## 数据规模统计"),
            code("show_table('dataset_stats.csv')"),
            md("## 派生数据画像表"),
            code("display(table('sequence_segments.csv'))\ndisplay(table('top_courses.csv').head(12))\ndisplay(table('category_summary.csv').head(12))"),
            md("## 数据画像图表"),
            code("show_section('数据画像')"),
        ],
        "02_kg_construction.ipynb": [
            md("# 02 课程知识图谱构建\n\n本 notebook 展示课程、知识点、教师、类别等节点及多类关系的构建结果。知识图谱来自 MOOCCube 官方关系文件。"),
            code(SETUP),
            md("## 原始 KG 统计"),
            code("show_table('kg_stats.csv')"),
            md("## 派生 KG 诊断表"),
            code("display(table('kg_node_summary.csv'))\ndisplay(table('kg_relation_summary.csv'))\ndisplay(table('concept_frequency.csv').head(20))"),
            md("## KG 诊断图表"),
            code("show_section('知识图谱')"),
            md("## KG schema"),
            code("show_fig('kg_schema.png')"),
        ],
        "03_baselines.ipynb": [
            md("# 03 基线模型与主对比实验\n\n本 notebook 汇总 PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG 与 KG-SASRec 的主实验结果。"),
            code(SETUP),
            md("## 主模型对比表"),
            code("main = show_table('main_comparison.csv')\nmain.sort_values('NDCG@10', ascending=False)"),
            md("## 相对 SASRec 的差值"),
            code("show_table('model_lift_vs_sasrec.csv')"),
            md("## 主实验图表"),
            code("show_section('实验结果')"),
            md("## 结果观察\n\n完整数据上 MC、ItemKNN 和 SASRec 是强基线，说明 MOOCCube 注册序列较短时，局部转移和共现信号非常强。KG-SASRec 的负结果需要在报告中如实解释。"),
        ],
        "04_kg_sasrec.ipynb": [
            md("# 04 KG-SASRec 与消融实验\n\n本 notebook 关注知识图谱增强序列推荐模型的贡献拆解，包括去掉 KG、去掉阶段门控、只保留 KG 等消融。"),
            code(SETUP),
            md("## 方法设计图"),
            code("show_section('方法设计')"),
            md("## 消融实验表"),
            code("show_table('ablation.csv')"),
            md("## 消融诊断图"),
            code("show_fig('ablation_ndcg.png')\nshow_fig('relation_ablation_diagnostic.png')"),
            md("## 学习阶段门控分布"),
            code("show_fig('stage_gate_distribution.png')"),
            md("## 阶段门控样本值"),
            code("show_table('stage_gate_values.csv', n=20)"),
        ],
        "05_experiments.ipynb": [
            md("# 05 分组、敏感性与效率实验\n\n本 notebook 汇总长尾课程、历史长度、学习阶段、KG 权重敏感性和效率分析，用于支撑论文的完整实验部分。"),
            code(SETUP),
            md("## 长尾课程分析"),
            code("show_table('tail_analysis.csv')"),
            md("## 用户历史长度分析"),
            code("show_table('history_length_analysis.csv')"),
            md("## 学习阶段分析"),
            code("show_table('stage_analysis.csv')"),
            md("## KG 权重敏感性"),
            code("show_table('sensitivity.csv')"),
            md("## 效率分析"),
            code("show_table('efficiency.csv')"),
            md("## 分组、鲁棒性和效率图表"),
            code("show_section('分组诊断')\nshow_section('鲁棒性')"),
        ],
        "06_visualization.ipynb": [
            md("# 06 论文图表与可解释性案例\n\n本 notebook 集中展示论文中使用的全部图表、图表目录和推荐解释案例，便于导出为课程提交材料。"),
            code(SETUP),
            md("## 图表目录"),
            code("display(CATALOG)"),
            md("## 全部论文图表"),
            code(
                "for _, row in CATALOG.iterrows():\n"
                "    display(Markdown(f'### 图 {int(row.figure_no)} {row.title}'))\n"
                "    display(Markdown(str(row.takeaway)))\n"
                "    display(Image(filename=str(FIGS / row.filename)))"
            ),
            md("## 可解释性案例表"),
            code("show_table('interpretability_cases_enriched.csv')"),
            md("## 可解释性图表"),
            code("show_section('解释案例')"),
        ],
    }

    for name, cells in notebooks.items():
        write_notebook(output_dir / name, cells)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("notebooks"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.results_dir.exists():
        raise SystemExit(f"Missing results directory: {args.results_dir}")
    build_notebooks(args.output_dir)
    print(f"Wrote course notebooks to {args.output_dir}")


if __name__ == "__main__":
    main()
