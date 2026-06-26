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

def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)

def show_table(name: str, n=None):
    df = table(name)
    display(df if n is None else df.head(n))
    return df

def show_fig(name: str):
    display(Image(filename=str(FIGS / name)))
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
            md("# 01 数据预处理与完整数据统计\n\n本 notebook 对 MOOCCube 完整数据的规模、序列分布、课程长尾分布和类别分布进行复核。实验结果来自完整数据运行输出，不使用削减版样本。"),
            code(SETUP),
            md("## 运行配置与完整数据声明\n\n`run_manifest.json` 记录了本次实验的完整数据来源、可评估用户规模和模型训练参数。"),
            code("manifest"),
            md("## 数据规模统计"),
            code("show_table('dataset_stats.csv')"),
            md("## 用户序列长度分布"),
            code("show_fig('user_sequence_lengths.png')"),
            md("## 课程长尾分布"),
            code("show_fig('course_long_tail.png')"),
            md("## 课程类别分布"),
            code("show_fig('category_distribution.png')"),
        ],
        "02_kg_construction.ipynb": [
            md("# 02 课程知识图谱构建\n\n本 notebook 展示课程、知识点、教师、类别等节点及多类关系的构建结果。知识图谱来自 MOOCCube 官方关系文件。"),
            code(SETUP),
            md("## 知识图谱统计"),
            code("show_table('kg_stats.csv')"),
            md("## 知识图谱 schema"),
            code("show_fig('kg_schema.png')"),
            md("## 可解释路径示例\n\n该图展示历史课程、推荐课程与共享概念之间的路径，用于说明 KG 推荐的解释方式。"),
            code("show_fig('kg_path_case.png')"),
        ],
        "03_baselines.ipynb": [
            md("# 03 基线模型与主对比实验\n\n本 notebook 汇总 PopRec、ItemKNN、MC、GRU4Rec、SASRec、SR-GNN、LightGCN-KG 与 KG-SASRec 的主实验结果。"),
            code(SETUP),
            md("## 主模型对比表"),
            code("main = show_table('main_comparison.csv')\nmain.sort_values('NDCG@10', ascending=False)"),
            md("## 主模型可视化"),
            code("show_fig('model_comparison.png')"),
            md("## 结果观察\n\n完整数据上 MC、ItemKNN 和 SASRec 是强基线，说明 MOOCCube 注册序列较短时，局部转移和共现信号非常强。"),
        ],
        "04_kg_sasrec.ipynb": [
            md("# 04 KG-SASRec 与消融实验\n\n本 notebook 关注知识图谱增强序列推荐模型的贡献拆解，包括去掉 KG、去掉阶段门控、只保留 KG 等消融。"),
            code(SETUP),
            md("## 消融实验表"),
            code("show_table('ablation.csv')"),
            md("## 消融实验图"),
            code("show_fig('ablation_ndcg.png')"),
            md("## 学习阶段门控分布"),
            code("show_fig('stage_gate_distribution.png')"),
            md("## 阶段门控样本值"),
            code("show_table('stage_gate_values.csv', n=20)"),
        ],
        "05_experiments.ipynb": [
            md("# 05 分组、敏感性与效率实验\n\n本 notebook 汇总长尾课程、历史长度、学习阶段、KG 权重敏感性和效率分析，用于支撑论文的完整实验部分。"),
            code(SETUP),
            md("## 长尾课程分析"),
            code("show_table('tail_analysis.csv')\nshow_fig('tail_recall.png')"),
            md("## 用户历史长度分析"),
            code("show_table('history_length_analysis.csv')"),
            md("## 学习阶段分析"),
            code("show_table('stage_analysis.csv')"),
            md("## KG 权重敏感性"),
            code("show_table('sensitivity.csv')\nshow_fig('kg_weight_sensitivity.png')"),
            md("## 效率分析"),
            code("show_table('efficiency.csv')\nshow_fig('efficiency_tradeoff.png')"),
        ],
        "06_visualization.ipynb": [
            md("# 06 论文图表与可解释性案例\n\n本 notebook 集中展示论文中使用的全部图表和推荐解释案例，便于导出为课程提交材料。"),
            code(SETUP),
            md("## 全部论文图表"),
            code(
                "for fig in sorted(FIGS.glob('*.png')):\n"
                "    display(Markdown(f'### {fig.name}'))\n"
                "    display(Image(filename=str(fig)))"
            ),
            md("## 可解释性案例表"),
            code("show_table('interpretability_cases.csv')"),
            md("## 注意力热力图案例"),
            code("show_fig('attention_heatmap_case.png')"),
            md("## KG 路径案例"),
            code("show_fig('kg_path_case.png')"),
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
