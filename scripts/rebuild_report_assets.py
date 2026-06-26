#!/usr/bin/env python3
"""Rebuild report-grade analysis tables and figures.

This script does not retrain recommendation models. It reads the full-data
prepared MOOCCube cache plus saved experiment outputs, then generates derived
tables and polished static charts for the course report, README, and notebooks.
"""

from __future__ import annotations

import argparse
import math
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns


TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

NEUTRAL = {
    "open": TOKENS["panel"],
    "xlight": "#F4F5F7",
    "light": "#E2E5EA",
    "base": "#C5CAD3",
    "mid": "#7A828F",
    "dark": "#464C55",
}

COLORS = {
    "blue": {"xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"},
    "gold": {"xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"},
    "orange": {"xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"},
    "olive": {"xlight": "#D8ECBD", "light": "#BEEB96", "base": "#A3D576", "mid": "#71B436", "dark": "#386411"},
    "pink": {"xlight": "#FCDAD6", "light": "#F5BACC", "base": "#F390CA", "mid": "#BD569B", "dark": "#8A3A6F"},
}

MODEL_COLORS = {
    "MC": COLORS["gold"]["mid"],
    "ItemKNN": COLORS["blue"]["mid"],
    "SASRec": COLORS["olive"]["mid"],
    "KG-SASRec": COLORS["orange"]["mid"],
    "SR-GNN": COLORS["pink"]["mid"],
    "GRU4Rec": COLORS["orange"]["base"],
    "PopRec": NEUTRAL["mid"],
    "LightGCN-KG": COLORS["blue"]["base"],
}

FIGURES: list[dict] = []


def register(filename: str, section: str, title: str, takeaway: str) -> None:
    FIGURES.append({"filename": filename, "section": section, "title": title, "takeaway": takeaway})


def add_fonts() -> None:
    for font_path in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]:
        if Path(font_path).exists():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = ["PingFang SC", "Arial Unicode MS", "STHeiti", "DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "STHeiti", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def use_theme() -> None:
    add_fonts()
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["muted"],
            "ytick.color": TOKENS["muted"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["PingFang SC", "Arial Unicode MS", "STHeiti", "DejaVu Sans"],
        },
    )


def add_header(fig, ax, title: str, subtitle: str, title_width: int = 54, subtitle_width: int = 86) -> None:
    ax.set_title("")
    title = textwrap.fill(title, width=title_width, break_long_words=False)
    subtitle = textwrap.fill(subtitle, width=subtitle_width, break_long_words=False)
    title_lines = title.count("\n") + 1
    subtitle_lines = subtitle.count("\n") + 1
    fig.subplots_adjust(top=max(0.70, 0.87 - 0.035 * (title_lines - 1) - 0.025 * (subtitle_lines - 1)))
    left = ax.get_position().x0
    fig.text(left, 0.975, title, ha="left", va="top", fontsize=15, fontweight="semibold", color=TOKENS["ink"], linespacing=1.08)
    fig.text(left, 0.925 - 0.038 * (title_lines - 1), subtitle, ha="left", va="top", fontsize=10.5, color=TOKENS["muted"], linespacing=1.16)
    sns.despine(ax=ax)


def save(fig, fig_dir: Path, svg_dir: Path, filename: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / filename, dpi=220, bbox_inches="tight")
    fig.savefig(svg_dir / filename.replace(".png", ".svg"), bbox_inches="tight")
    plt.close(fig)


def fmt_num(value) -> str:
    value = float(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def short_name(text: str, width: int = 18) -> str:
    text = str(text).replace("（自主模式）", "").replace("(自主模式)", "").strip()
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def concept_list(series: pd.Series) -> list[str]:
    values: list[str] = []
    for text in series.dropna().astype(str):
        values.extend([item for item in text.split(";") if item])
    return values


def read_inputs(data_dir: Path, results_dir: Path) -> dict:
    tables = results_dir / "tables"
    data = {
        "interactions": pd.read_csv(data_dir / "interactions.csv"),
        "courses": pd.read_csv(data_dir / "courses.csv"),
        "kg_edges": pd.read_csv(data_dir / "kg_edges.csv"),
    }
    for name in [
        "dataset_stats",
        "kg_stats",
        "main_comparison",
        "ablation",
        "tail_analysis",
        "history_length_analysis",
        "stage_analysis",
        "sensitivity",
        "efficiency",
        "interpretability_cases",
        "stage_gate_values",
    ]:
        data[name] = pd.read_csv(tables / f"{name}.csv")
    return data


def build_tables(data: dict, results_dir: Path) -> dict:
    tables_dir = results_dir / "tables"
    interactions = data["interactions"].copy()
    courses = data["courses"].copy()
    kg_edges = data["kg_edges"].copy()
    main = data["main_comparison"].copy()

    lengths = interactions.groupby("user_id")["course_id"].nunique().rename("sequence_length").reset_index()
    bins = [1, 2, 3, 5, 10, 20, 50, 200]
    labels = ["1", "2", "3-5", "6-10", "11-20", "21-50", "51+"]
    lengths["segment"] = pd.cut(lengths["sequence_length"], bins=bins, labels=labels, include_lowest=True, right=True)
    seq_segments = lengths.groupby("segment", observed=True).agg(Users=("user_id", "count"), MeanLength=("sequence_length", "mean")).reset_index()
    seq_segments["Share"] = seq_segments["Users"] / seq_segments["Users"].sum()

    course_counts = interactions["course_id"].value_counts().rename_axis("course_id").reset_index(name="Interactions")
    course_counts["Rank"] = np.arange(1, len(course_counts) + 1)
    course_counts["CumulativeInteractions"] = course_counts["Interactions"].cumsum()
    course_counts["CumulativeShare"] = course_counts["CumulativeInteractions"] / course_counts["Interactions"].sum()
    top_courses = course_counts.merge(courses[["course_id", "course_name", "category", "school"]], on="course_id", how="left")

    cat_courses = courses.groupby("category").agg(Courses=("course_id", "count")).reset_index()
    cat_interactions = interactions.merge(courses[["course_id", "category"]], on="course_id", how="left").groupby("category").agg(Interactions=("course_id", "count")).reset_index()
    category_summary = cat_courses.merge(cat_interactions, on="category", how="left").fillna({"Interactions": 0})
    category_summary["InteractionShare"] = category_summary["Interactions"] / category_summary["Interactions"].sum()
    category_summary = category_summary.sort_values("Interactions", ascending=False)

    relation_summary = kg_edges.groupby("relation").agg(Edges=("relation", "size"), MeanWeight=("weight", "mean")).reset_index().sort_values("Edges", ascending=False)
    relation_summary["Share"] = relation_summary["Edges"] / relation_summary["Edges"].sum()
    node_rows = []
    for node_type in ["course", "concept", "teacher", "category"]:
        nodes = pd.concat([
            kg_edges.loc[kg_edges["src_type"] == node_type, "src_id"],
            kg_edges.loc[kg_edges["dst_type"] == node_type, "dst_id"],
        ])
        node_rows.append({"NodeType": node_type, "Nodes": int(nodes.nunique())})
    node_summary = pd.DataFrame(node_rows)

    concept_counts = courses.assign(ConceptCount=courses["concepts"].fillna("").map(lambda x: len([p for p in str(x).split(";") if p])))
    concept_freq = pd.Series(concept_list(courses["concepts"])).value_counts().rename_axis("Concept").reset_index(name="Courses")
    concept_freq["ShareOfCourses"] = concept_freq["Courses"] / len(courses)

    monthly = interactions.assign(date=pd.to_datetime(interactions["timestamp"], unit="s", errors="coerce"))
    monthly = monthly.dropna(subset=["date"])
    monthly["Month"] = monthly["date"].dt.to_period("M").dt.to_timestamp()
    monthly = monthly.groupby("Month").agg(Enrollments=("course_id", "count"), ActiveUsers=("user_id", "nunique")).reset_index()

    metric_cols = ["Recall@5", "NDCG@5", "Recall@10", "NDCG@10", "Recall@20", "NDCG@20", "MRR"]
    metric_long = main.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    sasrec = main.loc[main["Model"] == "SASRec"].iloc[0]
    lift_rows = []
    for _, row in main.iterrows():
        lift_rows.append(
            {
                "Model": row["Model"],
                "DeltaRecall10": float(row["Recall@10"] - sasrec["Recall@10"]),
                "DeltaNDCG10": float(row["NDCG@10"] - sasrec["NDCG@10"]),
                "DeltaMRR": float(row["MRR"] - sasrec["MRR"]),
            }
        )
    lift = pd.DataFrame(lift_rows)

    case_table = data["interpretability_cases"].copy()
    if not case_table.empty:
        case_table["HistoryShort"] = case_table["HistoryCourses"].fillna("").map(lambda x: " -> ".join(short_name(p, 12) for p in str(x).split(" -> ")[-3:]))
        case_table["RecommendedShort"] = case_table["RecommendedCourse"].map(lambda x: short_name(x, 16))
        case_table["SharedConceptShort"] = case_table["SharedConcepts"].fillna("").map(lambda x: "、".join(short_name(p.replace("K_", ""), 9) for p in str(x).split(";")[:4] if p))

    derived = {
        "sequence_segments": seq_segments,
        "course_popularity": top_courses,
        "top_courses": top_courses.head(30),
        "category_summary": category_summary,
        "kg_relation_summary": relation_summary,
        "kg_node_summary": node_summary,
        "course_concept_summary": concept_counts[["course_id", "course_name", "category", "ConceptCount"]],
        "concept_frequency": concept_freq,
        "enrollment_timeline": monthly,
        "model_metric_long": metric_long,
        "model_lift_vs_sasrec": lift,
        "interpretability_cases_enriched": case_table,
    }

    for name, df in derived.items():
        df.to_csv(tables_dir / f"{name}.csv", index=False)
    return derived


def plot_kpi_cards(data, derived, fig_dir, svg_dir):
    stats = data["dataset_stats"].set_index("Metric")["Value"].to_dict()
    cards = [
        ("用户", stats["Users"], "完整 MOOCCube 用户数"),
        ("课程", stats["Courses"], "全候选课程集合"),
        ("交互", stats["Interactions"], "用户-课程注册记录"),
        ("可评估用户", stats["Evaluable users"], "leave-one-out 样本"),
        ("KG 边", stats["Knowledge graph edges"], "课程知识图谱规模"),
        ("平均序列", stats["Mean sequence length"], "短序列是核心挑战"),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.axis("off")
    for i, (label, value, note) in enumerate(cards):
        row, col = divmod(i, 3)
        x, y = 0.055 + col * 0.315, 0.58 - row * 0.38
        box = FancyBboxPatch((x, y), 0.27, 0.28, boxstyle="round,pad=0.015,rounding_size=0.02", transform=ax.transAxes, facecolor=TOKENS["panel"], edgecolor=TOKENS["axis"], linewidth=1)
        ax.add_patch(box)
        ax.text(x + 0.025, y + 0.205, label, transform=ax.transAxes, fontsize=11, color=TOKENS["muted"])
        ax.text(x + 0.025, y + 0.115, fmt_num(value), transform=ax.transAxes, fontsize=26, color=TOKENS["ink"], fontweight="semibold")
        ax.text(x + 0.025, y + 0.045, note, transform=ax.transAxes, fontsize=9.5, color=TOKENS["muted"])
    ax.text(0.055, 0.965, "完整数据实验规模概览", transform=ax.transAxes, fontsize=16, fontweight="semibold", color=TOKENS["ink"], va="top")
    ax.text(0.055, 0.92, "数据来自完整 MOOCCube，本项目未抽样用户或课程；短序列和高稀疏度决定了实验难度。", transform=ax.transAxes, fontsize=10.5, color=TOKENS["muted"], va="top")
    save(fig, fig_dir, svg_dir, "dataset_overview_cards.png")
    register("dataset_overview_cards.png", "数据画像", "完整数据实验规模概览", "完整数据包含 199k 用户、706 门课程和 682k 交互，评估样本为 95k 用户。")


def plot_sequence_distribution(data, derived, fig_dir, svg_dir):
    lengths = data["interactions"].groupby("user_id")["course_id"].nunique()
    cap = lengths.clip(upper=30)
    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    sns.histplot(cap, bins=30, ax=ax, color=COLORS["blue"]["base"], edgecolor=TOKENS["panel"])
    ax.axvline(lengths.median(), color=COLORS["orange"]["dark"], linestyle="--", linewidth=1.3, label=f"中位数 {lengths.median():.0f}")
    ax.axvline(lengths.mean(), color=COLORS["pink"]["dark"], linestyle=":", linewidth=1.3, label=f"均值 {lengths.mean():.2f}")
    ax.set_xlabel("用户学习课程数（30 以上截尾显示）")
    ax.set_ylabel("用户数")
    ax.legend(frameon=False, loc="upper right")
    add_header(fig, ax, "用户学习序列高度偏短", "完整用户集合；x 轴对 30 门以上用户截尾，避免极端值遮蔽主体分布。")
    save(fig, fig_dir, svg_dir, "user_sequence_lengths.png")
    register("user_sequence_lengths.png", "数据画像", "用户学习序列高度偏短", "大部分用户只有很短的课程历史，解释了简单转移模型很强。")

    seg = derived["sequence_segments"].copy()
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    sns.barplot(data=seg, y="segment", x="Share", ax=ax, color=COLORS["blue"]["base"], edgecolor=COLORS["blue"]["dark"])
    for i, row in seg.iterrows():
        ax.text(row["Share"] + 0.006, i, f"{row['Share']:.1%} / {int(row['Users']):,}人", va="center", fontsize=9.5, color=TOKENS["ink"])
    ax.set_xlabel("用户占比")
    ax.set_ylabel("课程数分段")
    ax.set_xlim(0, min(1.0, seg["Share"].max() * 1.35))
    add_header(fig, ax, "短历史用户占据主体", "按用户已学课程数分段；短历史群体决定了推荐模型的主要评估权重。")
    save(fig, fig_dir, svg_dir, "sequence_length_segments.png")
    register("sequence_length_segments.png", "数据画像", "短历史用户占据主体", "短历史用户占多数，深度序列模型可利用的历史上下文有限。")


def plot_course_popularity(data, derived, fig_dir, svg_dir):
    pop = derived["course_popularity"].copy()
    fig, ax1 = plt.subplots(figsize=(10.5, 5.9))
    head = pop.head(60)
    ax1.bar(head["Rank"], head["Interactions"], color=COLORS["orange"]["base"], edgecolor=COLORS["orange"]["dark"], alpha=0.85)
    ax1.set_xlabel("课程排名")
    ax1.set_ylabel("交互数")
    ax2 = ax1.twinx()
    ax2.plot(pop["Rank"], pop["CumulativeShare"], color=COLORS["blue"]["mid"], linewidth=1.8)
    ax2.axhline(0.8, color=NEUTRAL["dark"], linestyle="--", linewidth=1)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("累计交互占比")
    top20_share = float(pop.loc[pop["Rank"] <= 20, "Interactions"].sum() / pop["Interactions"].sum())
    ax2.text(22, top20_share + 0.04, f"Top20 占 {top20_share:.1%}", color=COLORS["blue"]["dark"], fontsize=10)
    add_header(fig, ax1, "课程交互呈明显头部集中", "柱形显示 Top60 课程交互数，折线显示 706 门课程的累计交互占比。")
    save(fig, fig_dir, svg_dir, "course_long_tail.png")
    register("course_long_tail.png", "数据画像", "课程交互呈明显头部集中", "头部课程吸收大量交互，长尾推荐难度高。")

    top = pop.head(12).sort_values("Interactions", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    labels = [short_name(x, 22) for x in top["course_name"]]
    sns.barplot(x=top["Interactions"], y=labels, ax=ax, color=COLORS["gold"]["base"], edgecolor=COLORS["gold"]["dark"])
    for i, value in enumerate(top["Interactions"]):
        ax.text(value + top["Interactions"].max() * 0.01, i, fmt_num(value), va="center", fontsize=9, color=TOKENS["ink"])
    ax.set_xlabel("交互数")
    ax.set_ylabel("")
    ax.set_xlim(0, top["Interactions"].max() * 1.18)
    add_header(fig, ax, "Top 课程解释了热门偏置来源", "交互数最高的 12 门课程；热门课程与清华计算机、英语、通识课程高度相关。")
    save(fig, fig_dir, svg_dir, "top_courses_by_interactions.png")
    register("top_courses_by_interactions.png", "数据画像", "Top 课程解释了热门偏置来源", "热门课程集中在少数高注册课程上，PopRec/MC 因此拥有强基线。")


def plot_category_and_time(data, derived, fig_dir, svg_dir):
    cat = derived["category_summary"].head(14).sort_values("Interactions", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    y = np.arange(len(cat))
    ax.barh(y - 0.18, cat["Courses"], height=0.34, color=COLORS["blue"]["base"], edgecolor=COLORS["blue"]["dark"], label="课程数")
    ax.barh(y + 0.18, cat["Interactions"] / 1000, height=0.34, color=COLORS["orange"]["base"], edgecolor=COLORS["orange"]["dark"], label="交互数(k)")
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(x, 18) for x in cat["category"]])
    ax.set_xlabel("数量")
    ax.legend(frameon=False, loc="lower right")
    add_header(fig, ax, "类别覆盖不均衡，课程数与交互数并不完全一致", "Top14 类别；橙色交互数以千为单位，蓝色为课程数。")
    save(fig, fig_dir, svg_dir, "category_distribution.png")
    register("category_distribution.png", "数据画像", "类别覆盖不均衡", "类别既影响 same_category 边，也影响不同主题课程的曝光机会。")

    monthly = derived["enrollment_timeline"]
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    sns.lineplot(data=monthly, x="Month", y="Enrollments", ax=ax, color=COLORS["blue"]["mid"], marker="o", markersize=3, linewidth=1.3)
    ax.set_xlabel("月份")
    ax.set_ylabel("注册交互数")
    ax.tick_params(axis="x", rotation=35)
    add_header(fig, ax, "注册行为横跨多个学期并存在周期波动", "按月聚合用户-课程交互；用于确认序列时间戳可支撑时间排序。")
    save(fig, fig_dir, svg_dir, "enrollment_timeline_monthly.png")
    register("enrollment_timeline_monthly.png", "数据画像", "注册行为横跨多个学期", "时间戳不是随机字段，leave-one-out 划分有时间顺序基础。")


def plot_kg_diagnostics(data, derived, fig_dir, svg_dir):
    nodes = derived["kg_node_summary"].sort_values("Nodes", ascending=True)
    fig, ax = plt.subplots(figsize=(9.6, 5.3))
    palette = [COLORS["blue"]["base"], COLORS["olive"]["base"], COLORS["orange"]["base"], COLORS["pink"]["base"]]
    ax.barh(nodes["NodeType"], nodes["Nodes"], color=palette, edgecolor=NEUTRAL["dark"])
    for i, value in enumerate(nodes["Nodes"]):
        ax.text(value * 1.01, i, fmt_num(value), va="center", fontsize=10, color=TOKENS["ink"])
    ax.set_xlabel("节点数")
    ax.set_ylabel("节点类型")
    ax.set_xlim(0, nodes["Nodes"].max() * 1.18)
    add_header(fig, ax, "知识图谱节点由概念主导", "课程、知识点、教师和类别节点规模；概念节点远多于课程节点。")
    save(fig, fig_dir, svg_dir, "kg_node_composition.png")
    register("kg_node_composition.png", "知识图谱", "知识图谱节点由概念主导", "概念数量巨大，提供语义覆盖也带来噪声风险。")

    rel = derived["kg_relation_summary"].sort_values("Edges", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    sns.barplot(data=rel, y="relation", x="Edges", ax=ax, color=COLORS["olive"]["base"], edgecolor=COLORS["olive"]["dark"])
    for i, row in rel.iterrows():
        ax.text(row["Edges"] * 1.01, list(rel.index).index(i), f"{int(row['Edges']):,}", va="center", fontsize=9, color=TOKENS["ink"])
    ax.set_xlabel("边数")
    ax.set_ylabel("关系类型")
    ax.set_xlim(0, rel["Edges"].max() * 1.2)
    add_header(fig, ax, "图谱边集中在概念共现和概念层级", "完整 KG 关系分布；课程级先修边相对较少。")
    save(fig, fig_dir, svg_dir, "kg_relation_composition.png")
    register("kg_relation_composition.png", "知识图谱", "图谱边集中在概念共现和概念层级", "课程推荐真正需要的课程级约束边不足。")

    concept_counts = derived["course_concept_summary"]["ConceptCount"].clip(upper=220)
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    sns.histplot(concept_counts, bins=28, ax=ax, color=COLORS["pink"]["base"], edgecolor=TOKENS["panel"])
    ax.axvline(concept_counts.median(), color=NEUTRAL["dark"], linestyle="--", linewidth=1.2, label=f"中位数 {concept_counts.median():.0f}")
    ax.set_xlabel("每门课程关联概念数（220 以上截尾）")
    ax.set_ylabel("课程数")
    ax.legend(frameon=False)
    add_header(fig, ax, "课程概念数差异很大", "概念覆盖越丰富，KG 路径越多；但过多泛化概念可能削弱区分度。")
    save(fig, fig_dir, svg_dir, "course_concept_distribution.png")
    register("course_concept_distribution.png", "知识图谱", "课程概念数差异很大", "概念数量分布提示 KG 需要去噪和归一化。")

    freq = derived["concept_frequency"].head(20).sort_values("Courses", ascending=True)
    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    labels = [short_name(x.replace("K_", ""), 18) for x in freq["Concept"]]
    sns.barplot(x=freq["Courses"], y=labels, ax=ax, color=COLORS["orange"]["base"], edgecolor=COLORS["orange"]["dark"])
    ax.set_xlabel("覆盖课程数")
    ax.set_ylabel("高频概念")
    add_header(fig, ax, "高频泛化概念是 KG 噪声来源", "Top20 高频概念；大量通用词会把语义不相近课程错误连接。")
    save(fig, fig_dir, svg_dir, "concept_frequency_top20.png")
    register("concept_frequency_top20.png", "知识图谱", "高频泛化概念是 KG 噪声来源", "泛化概念解释了 KG 融合未稳定提升整体精度。")


def plot_method_diagrams(fig_dir, svg_dir):
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.axis("off")
    steps = [
        ("完整 MOOCCube", "用户序列\\n课程信息\\nKG 关系", COLORS["blue"]),
        ("数据划分", "Train 历史\\nValidation 倒二\\nTest 最后一门", COLORS["gold"]),
        ("模型比较", "Pop/ItemKNN/MC\\nGRU/SAS/SR-GNN\\nLightGCN-KG", COLORS["olive"]),
        ("KG-SASRec", "序列分数\\n图谱分数\\n阶段门控融合", COLORS["orange"]),
        ("完整评估", "主对比\\n消融/分组\\n敏感性/解释", COLORS["pink"]),
    ]
    xs = np.linspace(0.06, 0.82, len(steps))
    for i, (title, body, color) in enumerate(steps):
        x = xs[i]
        box = FancyBboxPatch((x, 0.36), 0.15, 0.34, boxstyle="round,pad=0.012,rounding_size=0.02", transform=ax.transAxes, facecolor=color["xlight"], edgecolor=color["dark"], linewidth=1.1)
        ax.add_patch(box)
        ax.text(x + 0.075, 0.62, title, transform=ax.transAxes, ha="center", va="center", fontsize=11, fontweight="semibold", color=TOKENS["ink"])
        ax.text(x + 0.075, 0.47, body, transform=ax.transAxes, ha="center", va="center", fontsize=9.5, color=TOKENS["muted"], linespacing=1.28)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.155, 0.53), (xs[i + 1] - 0.01, 0.53), transform=ax.transAxes, arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color=NEUTRAL["dark"]))
    ax.text(0.06, 0.92, "实验流程从完整数据到分组诊断闭环", transform=ax.transAxes, fontsize=15, fontweight="semibold", color=TOKENS["ink"])
    ax.text(0.06, 0.85, "所有结果表和图表由脚本生成，数据集不进入 GitHub，结果资产进入 results/。", transform=ax.transAxes, fontsize=10.5, color=TOKENS["muted"])
    save(fig, fig_dir, svg_dir, "method_pipeline.png")
    register("method_pipeline.png", "方法设计", "实验流程从完整数据到分组诊断闭环", "项目不只跑主表，还包含数据、KG、分组、敏感性和解释诊断。")

    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    ax.axis("off")
    x0, y0, width = 0.10, 0.48, 0.80
    parts = [("训练历史", 0.64, COLORS["blue"]), ("验证目标", 0.18, COLORS["gold"]), ("测试目标", 0.18, COLORS["orange"])]
    start = x0
    for label, frac, color in parts:
        rect = Rectangle((start, y0), width * frac, 0.16, transform=ax.transAxes, facecolor=color["base"], edgecolor=color["dark"], linewidth=1)
        ax.add_patch(rect)
        ax.text(start + width * frac / 2, y0 + 0.08, label, transform=ax.transAxes, ha="center", va="center", fontsize=11, color=TOKENS["ink"], fontweight="semibold")
        start += width * frac
    ax.text(x0, 0.28, "用户序列：c1, c2, ..., c(t-2), c(t-1), c(t)", transform=ax.transAxes, fontsize=11, color=TOKENS["muted"])
    ax.text(x0, 0.88, "Leave-one-out 划分保证时间顺序", transform=ax.transAxes, fontsize=15, fontweight="semibold", color=TOKENS["ink"])
    ax.text(x0, 0.80, "每个可评估用户至少 3 门课程；最后一门用于测试，倒数第二门用于验证，其余为训练历史。", transform=ax.transAxes, fontsize=10.5, color=TOKENS["muted"])
    save(fig, fig_dir, svg_dir, "data_split_protocol.png")
    register("data_split_protocol.png", "方法设计", "Leave-one-out 划分保证时间顺序", "评估任务是下一门课程预测，而不是随机分类。")

    x = np.linspace(0, 1, 100)
    alpha = 0.35 * (0.7 + 0.8 / (1 + np.exp(-(1.8 * (1 - x) - 1.2 * x))))
    fig, ax = plt.subplots(figsize=(10.4, 5.3))
    ax.plot(x, alpha, color=COLORS["orange"]["mid"], linewidth=2)
    ax.fill_between(x, alpha, alpha.min(), color=COLORS["orange"]["xlight"], alpha=0.8)
    ax.set_xlabel("历史与当前课程知识点重合度（越高越像深化）")
    ax.set_ylabel("动态 KG 融合权重")
    ax.annotate("探索阶段\\n提高 KG 信号", xy=(0.12, alpha[12]), xytext=(0.20, alpha.max() + 0.015), arrowprops={"arrowstyle": "->", "color": NEUTRAL["dark"]}, fontsize=10, color=TOKENS["ink"])
    ax.annotate("深化阶段\\n更依赖序列", xy=(0.82, alpha[82]), xytext=(0.62, alpha.min() + 0.02), arrowprops={"arrowstyle": "->", "color": NEUTRAL["dark"]}, fontsize=10, color=TOKENS["ink"])
    add_header(fig, ax, "阶段门控试图区分探索和深化", "示意图基于当前轻量门控函数；真实实验还需由分组指标验证是否有效。")
    save(fig, fig_dir, svg_dir, "stage_gate_mechanism.png")
    register("stage_gate_mechanism.png", "方法设计", "阶段门控试图区分探索和深化", "门控设计合理但实验显示当前函数还不够稳定。")

    graph = nx.DiGraph()
    edges = [
        ("课程", "知识点", "has_concept"),
        ("课程", "教师", "taught_by"),
        ("课程", "类别", "has_category"),
        ("知识点", "知识点", "prerequisite/parent"),
        ("课程", "课程", "same_teacher/same_category"),
    ]
    graph.add_edges_from([(a, b) for a, b, _ in edges])
    pos = {"课程": (0, 0), "知识点": (1.5, 0.85), "教师": (1.5, 0), "类别": (1.5, -0.85)}
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    node_colors = [COLORS["blue"]["base"], COLORS["olive"]["base"], COLORS["gold"]["base"], COLORS["pink"]["base"]]
    nx.draw_networkx_nodes(graph, pos, node_size=2800, node_color=node_colors, edgecolors=NEUTRAL["dark"], linewidths=1, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=12, font_color=TOKENS["ink"], ax=ax)
    nx.draw_networkx_edges(graph, pos, arrowstyle="-|>", arrowsize=16, width=1.2, edge_color=NEUTRAL["dark"], connectionstyle="arc3,rad=0.08", ax=ax)
    nx.draw_networkx_edge_labels(graph, pos, edge_labels={(a, b): label for a, b, label in edges}, font_size=8.5, ax=ax, label_pos=0.5)
    ax.axis("off")
    add_header(fig, ax, "课程知识图谱 schema", "节点包括课程、知识点、教师和类别；边既有语义关系，也有同类/同教师弱关系。")
    save(fig, fig_dir, svg_dir, "kg_schema.png")
    register("kg_schema.png", "方法设计", "课程知识图谱 schema", "图谱提供可解释路径，但关系质量决定融合收益。")


def plot_model_results(data, derived, fig_dir, svg_dir):
    main = data["main_comparison"].sort_values("NDCG@10", ascending=True)
    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    colors = [MODEL_COLORS.get(m, COLORS["blue"]["base"]) for m in main["Model"]]
    ax.barh(main["Model"], main["NDCG@10"], color=colors, edgecolor=NEUTRAL["dark"])
    for i, (_, row) in enumerate(main.iterrows()):
        ax.text(row["NDCG@10"] + 0.004, i, f"{row['NDCG@10']:.3f}", va="center", fontsize=9.5, color=TOKENS["ink"])
    ax.set_xlabel("NDCG@10")
    ax.set_ylabel("")
    ax.set_xlim(0, main["NDCG@10"].max() * 1.18)
    add_header(fig, ax, "MC、ItemKNN、SASRec 构成强基线", "完整可评估用户 95,423；指标为全候选课程排序下的 NDCG@10。")
    save(fig, fig_dir, svg_dir, "model_comparison.png")
    register("model_comparison.png", "实验结果", "MC、ItemKNN、SASRec 构成强基线", "KG-SASRec 没有在整体 NDCG@10 上超过 SASRec。")

    heat = data["main_comparison"].set_index("Model")[["Recall@5", "NDCG@5", "Recall@10", "NDCG@10", "Recall@20", "NDCG@20", "MRR"]]
    heat = heat.loc[data["main_comparison"].sort_values("NDCG@10", ascending=False)["Model"]]
    fig, ax = plt.subplots(figsize=(11.4, 6.2))
    sns.heatmap(heat, ax=ax, cmap=sns.light_palette(COLORS["blue"]["mid"], as_cmap=True), annot=True, fmt=".3f", linewidths=0.6, linecolor=TOKENS["panel"], cbar_kws={"label": "Score"})
    ax.set_xlabel("指标")
    ax.set_ylabel("模型")
    add_header(fig, ax, "多指标热力图显示排序基本一致", "Recall、NDCG、MRR 均显示 MC/ItemKNN/SASRec 领先。")
    save(fig, fig_dir, svg_dir, "model_metric_heatmap.png")
    register("model_metric_heatmap.png", "实验结果", "多指标热力图显示排序基本一致", "主结论不是单个指标偶然造成。")

    main2 = data["main_comparison"]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    for _, row in main2.iterrows():
        ax.scatter(row["Recall@10"], row["NDCG@10"], s=260 if row["Model"] in ["SASRec", "KG-SASRec", "MC"] else 150, color=MODEL_COLORS.get(row["Model"], COLORS["blue"]["base"]), edgecolor=NEUTRAL["dark"], linewidth=0.8)
        ax.text(row["Recall@10"] + 0.003, row["NDCG@10"], row["Model"], fontsize=9, color=TOKENS["ink"], va="center")
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("NDCG@10")
    add_header(fig, ax, "召回率和排序质量没有明显背离", "每个点为一个模型；右上角同时代表命中更多、排名更靠前。")
    save(fig, fig_dir, svg_dir, "recall_ndcg_tradeoff.png")
    register("recall_ndcg_tradeoff.png", "实验结果", "召回率和排序质量没有明显背离", "KG-SASRec 在 Recall@10 接近 SR-GNN，但排序质量低于 SASRec。")

    lift = derived["model_lift_vs_sasrec"].sort_values("DeltaNDCG10")
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    cols = [COLORS["olive"]["base"] if v >= 0 else COLORS["orange"]["base"] for v in lift["DeltaNDCG10"]]
    ax.barh(lift["Model"], lift["DeltaNDCG10"], color=cols, edgecolor=NEUTRAL["dark"])
    ax.axvline(0, color=NEUTRAL["dark"], linewidth=1)
    for i, row in enumerate(lift.itertuples(index=False)):
        ax.text(row.DeltaNDCG10 + (0.002 if row.DeltaNDCG10 >= 0 else -0.002), i, f"{row.DeltaNDCG10:+.3f}", va="center", ha="left" if row.DeltaNDCG10 >= 0 else "right", fontsize=9.5, color=TOKENS["ink"])
    ax.set_xlabel("相对 SASRec 的 NDCG@10 差值")
    ax.set_ylabel("")
    add_header(fig, ax, "相对 SASRec 的差值暴露 KG 融合损失", "正值优于 SASRec，负值弱于 SASRec；KG-SASRec 整体为负。")
    save(fig, fig_dir, svg_dir, "model_gap_vs_sasrec.png")
    register("model_gap_vs_sasrec.png", "实验结果", "相对 SASRec 的差值暴露 KG 融合损失", "知识图谱信号在当前融合方式下拉低整体排序指标。")


def plot_ablation_and_segments(data, derived, fig_dir, svg_dir):
    ab = data["ablation"].copy()
    ab = ab.sort_values("NDCG@10", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    sns.barplot(data=ab, y="Variant", x="NDCG@10", ax=ax, color=COLORS["pink"]["base"], edgecolor=COLORS["pink"]["dark"])
    for i, (_, row) in enumerate(ab.iterrows()):
        ax.text(row["NDCG@10"] + 0.004, i, f"{row['NDCG@10']:.3f}", va="center", fontsize=9, color=TOKENS["ink"])
    ax.set_xlabel("NDCG@10")
    ax.set_ylabel("消融变体")
    ax.set_xlim(0, ab["NDCG@10"].max() * 1.17)
    add_header(fig, ax, "消融实验显示序列信号仍是主贡献", "Only-Seq / w/o KG 最高，说明当前 KG 融合需要去噪和更强关系建模。")
    save(fig, fig_dir, svg_dir, "ablation_ndcg.png")
    register("ablation_ndcg.png", "实验结果", "消融实验显示序列信号仍是主贡献", "KG 模块没有稳定提升整体指标，是论文需要正视的负结果。")

    rel = ab[ab["Variant"].str.contains("Prerequisite|Concept|Teacher", regex=True)].copy()
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    sns.barplot(data=rel, y="Variant", x="NDCG@10", ax=ax, color=COLORS["gold"]["base"], edgecolor=COLORS["gold"]["dark"])
    ax.axvline(float(data["ablation"].loc[data["ablation"]["Variant"] == "KG-SASRec", "NDCG@10"].iloc[0]), color=NEUTRAL["dark"], linestyle="--", linewidth=1, label="完整 KG-SASRec")
    ax.legend(frameon=False)
    ax.set_xlabel("NDCG@10")
    ax.set_ylabel("关系级消融")
    ax.set_xlim(max(0, rel["NDCG@10"].min() - 0.01), rel["NDCG@10"].max() + 0.02)
    add_header(fig, ax, "关系级消融当前无法区分贡献", "三个关系过滤版本与完整模型相同，说明轻量 KG scorer 对关系类型利用不足。")
    save(fig, fig_dir, svg_dir, "relation_ablation_diagnostic.png")
    register("relation_ablation_diagnostic.png", "实验结果", "关系级消融当前无法区分贡献", "这是实现和方法设计的真实局限，应在报告中说明。")

    tail = data["tail_analysis"].pivot(index="Model", columns="Group", values="Recall@10").reindex(columns=["Head", "Middle", "Tail"])
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    sns.heatmap(tail, ax=ax, cmap=sns.light_palette(COLORS["orange"]["mid"], as_cmap=True), annot=True, fmt=".3f", linewidths=0.6, linecolor=TOKENS["panel"], cbar_kws={"label": "Recall@10"})
    ax.set_xlabel("课程流行度分组")
    ax.set_ylabel("模型")
    add_header(fig, ax, "长尾课程几乎无法被命中", "按测试目标流行度分组；Middle/Tail 的 Recall@10 接近 0。")
    save(fig, fig_dir, svg_dir, "tail_recall.png")
    register("tail_recall.png", "分组诊断", "长尾课程几乎无法被命中", "知识图谱未能缓解长尾命中问题。")

    mix = data["tail_analysis"].drop_duplicates("Group")[["Group", "Users"]].set_index("Group").reindex(["Head", "Middle", "Tail"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    sns.barplot(data=mix, x="Group", y="Users", ax=ax, palette=[COLORS["blue"]["base"], COLORS["gold"]["base"], COLORS["pink"]["base"]], hue="Group", legend=False, edgecolor=NEUTRAL["dark"])
    for i, row in mix.iterrows():
        ax.text(i, row["Users"] * 1.02, f"{int(row['Users']):,}", ha="center", fontsize=10, color=TOKENS["ink"])
    ax.set_xlabel("测试目标课程分组")
    ax.set_ylabel("用户数")
    add_header(fig, ax, "测试目标主要落在头部课程", "用户数分布解释了整体指标为什么容易被头部课程主导。")
    save(fig, fig_dir, svg_dir, "tail_user_mix.png")
    register("tail_user_mix.png", "分组诊断", "测试目标主要落在头部课程", "整体指标对长尾改善不敏感，需要单独分组报告。")

    hist = data["history_length_analysis"].pivot(index="Model", columns="Group", values="NDCG@10").reindex(columns=["Short", "Medium", "Long"])
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    sns.heatmap(hist, ax=ax, cmap=sns.light_palette(COLORS["blue"]["mid"], as_cmap=True), annot=True, fmt=".3f", linewidths=0.6, linecolor=TOKENS["panel"], cbar_kws={"label": "NDCG@10"})
    ax.set_xlabel("用户历史长度")
    ax.set_ylabel("模型")
    add_header(fig, ax, "SASRec 在各历史长度组都保持领先", "按训练历史长度分组；Short 组用户数最多。")
    save(fig, fig_dir, svg_dir, "history_length_heatmap.png")
    register("history_length_heatmap.png", "分组诊断", "SASRec 在各历史长度组都保持领先", "当前 KG 融合没有解决短历史用户问题。")

    stage = data["stage_analysis"].copy()
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    sns.barplot(data=stage, x="Group", y="NDCG@10", hue="Model", ax=ax, palette={m: MODEL_COLORS.get(m, COLORS["blue"]["base"]) for m in stage["Model"].unique()}, edgecolor=NEUTRAL["dark"])
    ax.set_xlabel("学习阶段")
    ax.set_ylabel("NDCG@10")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.02), ncol=3)
    add_header(fig, ax, "KG 信号只在探索组接近 SASRec", "Explore/Mixed/Deepen 由目标课程与历史知识点重合度划分。")
    save(fig, fig_dir, svg_dir, "stage_analysis_ndcg.png")
    register("stage_analysis_ndcg.png", "分组诊断", "KG 信号只在探索组接近 SASRec", "KG-SASRec 对探索型样本略有价值，但深化阶段被 SASRec 拉开。")

    pivot = stage.pivot(index="Group", columns="Model", values="NDCG@10")
    gain = (pivot["KG-SASRec"] - pivot["SASRec"]).reindex(["Explore", "Mixed", "Deepen"]).reset_index(name="Delta")
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    cols = [COLORS["olive"]["base"] if v >= 0 else COLORS["orange"]["base"] for v in gain["Delta"]]
    ax.bar(gain["Group"], gain["Delta"], color=cols, edgecolor=NEUTRAL["dark"])
    ax.axhline(0, color=NEUTRAL["dark"], linewidth=1)
    for i, row in gain.iterrows():
        ax.text(i, row["Delta"] + (0.004 if row["Delta"] >= 0 else -0.004), f"{row['Delta']:+.3f}", ha="center", va="bottom" if row["Delta"] >= 0 else "top", fontsize=10, color=TOKENS["ink"])
    ax.set_xlabel("学习阶段")
    ax.set_ylabel("KG-SASRec - SASRec 的 NDCG@10")
    add_header(fig, ax, "探索组是 KG 融合最接近成功的场景", "差值越接近或高于 0，说明 KG 融合越有价值。")
    save(fig, fig_dir, svg_dir, "stage_gain_vs_sasrec.png")
    register("stage_gain_vs_sasrec.png", "分组诊断", "探索组是 KG 融合最接近成功的场景", "后续应在探索阶段增强 KG，在深化阶段回退到序列模型。")


def plot_sensitivity_and_efficiency(data, derived, fig_dir, svg_dir):
    sens = data["sensitivity"]
    alpha = sens[sens["Parameter"] == "kg_alpha"].copy()
    alpha["Value"] = alpha["Value"].astype(float)
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(alpha["Value"], alpha["NDCG@10"], color=COLORS["blue"]["mid"], marker="o", label="NDCG@10")
    ax.plot(alpha["Value"], alpha["Recall@10"], color=COLORS["orange"]["mid"], marker="s", label="Recall@10")
    ax.set_xlabel("KG 权重 alpha")
    ax.set_ylabel("指标")
    ax.legend(frameon=False)
    add_header(fig, ax, "KG 权重越高，整体指标越低", "固定融合权重敏感性；alpha=0 等价 Only-Seq/SASRec。")
    save(fig, fig_dir, svg_dir, "kg_weight_sensitivity.png")
    register("kg_weight_sensitivity.png", "鲁棒性", "KG 权重越高，整体指标越低", "当前 KG 信号应被谨慎使用，不能简单加权增强。")

    gate = sens[sens["Parameter"] == "stage_gate"].copy()
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    sns.barplot(data=gate, x="Value", y="NDCG@10", ax=ax, hue="Value", palette={"False": COLORS["gold"]["base"], "True": COLORS["orange"]["base"]}, legend=False, edgecolor=NEUTRAL["dark"])
    for i, row in gate.reset_index(drop=True).iterrows():
        ax.text(i, row["NDCG@10"] + 0.002, f"{row['NDCG@10']:.3f}", ha="center", fontsize=10, color=TOKENS["ink"])
    ax.set_xlabel("是否开启阶段门控")
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0, gate["NDCG@10"].max() * 1.18)
    add_header(fig, ax, "阶段门控未带来整体提升", "动态门控略低于固定权重，说明门控函数需要重新学习或校准。")
    save(fig, fig_dir, svg_dir, "stage_gate_sensitivity.png")
    register("stage_gate_sensitivity.png", "鲁棒性", "阶段门控未带来整体提升", "当前阶段门控是一个待改进模块，而非已验证增益。")

    gate_values = data["stage_gate_values"].copy()
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    sns.histplot(gate_values["gate_value"], bins=30, ax=ax, color=COLORS["olive"]["base"], edgecolor=TOKENS["panel"])
    ax.set_xlabel("动态 KG 融合权重")
    ax.set_ylabel("用户数")
    add_header(fig, ax, "动态门控值集中在较窄区间", "95,423 个可评估用户；权重集中说明门控区分度不足。")
    save(fig, fig_dir, svg_dir, "stage_gate_distribution.png")
    register("stage_gate_distribution.png", "鲁棒性", "动态门控值集中在较窄区间", "门控没有拉开足够差异，是效果不佳的原因之一。")

    eff = data["efficiency"].copy()
    fig, ax = plt.subplots(figsize=(10.2, 5.7))
    x = eff["TrainTimeSec"].replace(0, 0.01)
    sizes = np.maximum(eff["Params"] / max(eff["Params"].max(), 1), 0.08) * 900
    for _, row in eff.iterrows():
        ax.scatter(max(row["TrainTimeSec"], 0.01), row["NDCG@10"], s=max(row["Params"] / max(eff["Params"].max(), 1), 0.08) * 900, color=MODEL_COLORS.get(row["Model"], COLORS["blue"]["base"]), edgecolor=NEUTRAL["dark"], alpha=0.88)
        ax.text(max(row["TrainTimeSec"], 0.01) * 1.08, row["NDCG@10"], row["Model"], fontsize=9, va="center", color=TOKENS["ink"])
    ax.set_xscale("log")
    ax.set_xlabel("训练时间秒（log）")
    ax.set_ylabel("NDCG@10")
    add_header(fig, ax, "MC 拥有最高效果/成本比", "点大小表示参数量；深度模型耗时更高但并不总是更准。")
    save(fig, fig_dir, svg_dir, "efficiency_tradeoff.png")
    register("efficiency_tradeoff.png", "鲁棒性", "MC 拥有最高效果/成本比", "课程项目应把简单模型作为强基线，而不能只堆复杂模型。")

    cost = eff.sort_values("TrainTimeSec", ascending=True)
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.barh(cost["Model"], cost["TrainTimeSec"], color=[MODEL_COLORS.get(m, COLORS["blue"]["base"]) for m in cost["Model"]], edgecolor=NEUTRAL["dark"])
    ax.set_xscale("log")
    ax.set_xlabel("训练时间秒（log）")
    ax.set_ylabel("")
    add_header(fig, ax, "训练成本跨度超过三个数量级", "CPU 环境下记录训练时间；PopRec/MC 近乎即时，SASRec/KG-SASRec 需分钟级。")
    save(fig, fig_dir, svg_dir, "training_time_by_model.png")
    register("training_time_by_model.png", "鲁棒性", "训练成本跨度超过三个数量级", "效率分析是课程项目中选择可复现方案的重要依据。")


def plot_cases(data, derived, fig_dir, svg_dir):
    cases = derived["interpretability_cases_enriched"].head(5)
    if cases.empty:
        return
    fig, ax = plt.subplots(figsize=(12.0, 6.5))
    ax.axis("off")
    for i, row in cases.reset_index(drop=True).iterrows():
        y = 0.83 - i * 0.16
        ax.add_patch(FancyBboxPatch((0.04, y - 0.105), 0.92, 0.125, boxstyle="round,pad=0.01,rounding_size=0.015", transform=ax.transAxes, facecolor=TOKENS["panel"], edgecolor=TOKENS["axis"], linewidth=1))
        ax.text(0.06, y, f"案例 {i+1}  Rank {int(row['Rank'])}", transform=ax.transAxes, fontsize=10, fontweight="semibold", color=COLORS["orange"]["dark"], va="center")
        ax.text(0.18, y, f"历史：{row['HistoryShort']}", transform=ax.transAxes, fontsize=9.5, color=TOKENS["ink"], va="center")
        ax.text(0.18, y - 0.045, f"推荐：{row['RecommendedShort']}  |  共享概念：{row['SharedConceptShort'] or '无明显共享概念'}", transform=ax.transAxes, fontsize=9.2, color=TOKENS["muted"], va="center")
    ax.text(0.04, 0.97, "可解释案例揭示：有路径不等于有高质量因果解释", transform=ax.transAxes, fontsize=15, fontweight="semibold", color=TOKENS["ink"], va="top")
    ax.text(0.04, 0.925, "案例来自 KG-SASRec 命中样本；共享概念中存在“作业、使用、努力”等泛化词，提示 KG 需要去噪。", transform=ax.transAxes, fontsize=10.5, color=TOKENS["muted"], va="top")
    save(fig, fig_dir, svg_dir, "interpretability_case_cards.png")
    register("interpretability_case_cards.png", "解释案例", "有路径不等于有高质量因果解释", "当前解释能给出线索，但共享概念质量参差不齐。")

    courses = data["courses"].copy()
    concept_map = {row.course_id: set(str(row.concepts).split(";")) if pd.notna(row.concepts) else set() for row in courses.itertuples(index=False)}
    rows = []
    labels = []
    for _, row in cases.iterrows():
        rec = row["RecommendedCourseId"]
        rec_concepts = concept_map.get(rec, set())
        hist = str(row["HistoryCourseIds"]).split(";")[-6:]
        vals = []
        for cid in hist:
            c = concept_map.get(cid, set())
            vals.append(len(c & rec_concepts) / max(len(c | rec_concepts), 1))
        while len(vals) < 6:
            vals.insert(0, np.nan)
        rows.append(vals[-6:])
        labels.append(short_name(row["RecommendedCourse"], 12))
    mat = pd.DataFrame(rows, index=labels, columns=[f"t-{i}" for i in range(5, -1, -1)])
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    sns.heatmap(mat, ax=ax, cmap=sns.light_palette(COLORS["blue"]["mid"], as_cmap=True), annot=True, fmt=".3f", linewidths=0.6, linecolor=TOKENS["panel"], cbar_kws={"label": "概念 Jaccard"})
    ax.set_xlabel("历史课程位置")
    ax.set_ylabel("推荐课程")
    add_header(fig, ax, "多案例注意力近似热力图比单行图更可读", "用历史课程与推荐课程的概念重合度近似解释信号，展示 5 个命中案例。")
    save(fig, fig_dir, svg_dir, "attention_heatmap_case.png")
    register("attention_heatmap_case.png", "解释案例", "多案例注意力近似热力图比单行图更可读", "部分命中依赖极弱的概念重合，解释质量需要人工审查。")

    row = cases.iloc[0]
    rec = row["RecommendedCourseId"]
    hist = str(row["HistoryCourseIds"]).split(";")[-3:]
    course_name = dict(zip(courses["course_id"], courses["course_name"]))
    rec_concepts = concept_map.get(rec, set())
    graph = nx.Graph()
    graph.add_node(short_name(course_name.get(rec, rec), 12), kind="推荐课程")
    rec_label = short_name(course_name.get(rec, rec), 12)
    for cid in hist:
        h_label = short_name(course_name.get(cid, cid), 12)
        graph.add_node(h_label, kind="历史课程")
        shared = [x.replace("K_", "") for x in list(concept_map.get(cid, set()) & rec_concepts)[:2]]
        if not shared:
            graph.add_edge(h_label, rec_label)
        for concept in shared:
            c_label = short_name(concept, 10)
            graph.add_node(c_label, kind="共享概念")
            graph.add_edge(h_label, c_label)
            graph.add_edge(c_label, rec_label)
    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    pos = nx.spring_layout(graph, seed=8, k=1.3)
    color_map = {"推荐课程": COLORS["orange"]["base"], "历史课程": COLORS["blue"]["base"], "共享概念": COLORS["olive"]["base"]}
    node_colors = [color_map[graph.nodes[n]["kind"]] for n in graph.nodes]
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=NEUTRAL["base"], width=1.2)
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, edgecolors=NEUTRAL["dark"], node_size=1900, linewidths=1)
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=9, font_color=TOKENS["ink"])
    ax.axis("off")
    add_header(fig, ax, "KG 路径图需要同时展示价值与噪声", "蓝色为历史课程，橙色为推荐课程，绿色为共享概念；路径可解释但不一定语义强。")
    save(fig, fig_dir, svg_dir, "kg_path_case.png")
    register("kg_path_case.png", "解释案例", "KG 路径图需要同时展示价值与噪声", "解释路径可读性提高后，更容易发现共享概念泛化问题。")


def build_all(data_dir: Path, results_dir: Path) -> None:
    use_theme()
    data = read_inputs(data_dir, results_dir)
    derived = build_tables(data, results_dir)
    fig_dir = results_dir / "figures"
    svg_dir = results_dir / "figures_svg"
    plot_kpi_cards(data, derived, fig_dir, svg_dir)
    plot_sequence_distribution(data, derived, fig_dir, svg_dir)
    plot_course_popularity(data, derived, fig_dir, svg_dir)
    plot_category_and_time(data, derived, fig_dir, svg_dir)
    plot_kg_diagnostics(data, derived, fig_dir, svg_dir)
    plot_method_diagrams(fig_dir, svg_dir)
    plot_model_results(data, derived, fig_dir, svg_dir)
    plot_ablation_and_segments(data, derived, fig_dir, svg_dir)
    plot_sensitivity_and_efficiency(data, derived, fig_dir, svg_dir)
    plot_cases(data, derived, fig_dir, svg_dir)

    catalog = pd.DataFrame(FIGURES)
    catalog.insert(0, "figure_no", np.arange(1, len(catalog) + 1))
    catalog.to_csv(results_dir / "tables" / "chart_catalog.csv", index=False)
    print(f"Generated {len(catalog)} report figures and chart_catalog.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/mooccube_full"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    build_all(args.data_dir, args.results_dir)


if __name__ == "__main__":
    main()
