# -*- coding: utf-8 -*-
"""在线教育学习行为数据分析系统

该模块提供完整的在线教育学习行为数据分析功能，包括数据生成、清洗、
统计分析、可视化和业务分析报告。采用模块化架构设计，确保高可维护性和扩展性。

版本: 2.0.0
作者: 在线教育数据分析团队
创建日期: 2024-01-15
更新日期: 2024-04-16
Python版本: 3.8+
依赖: pandas, numpy, matplotlib

变更日志:
    - 2.0.0: 完整架构重构，模块化分层，类型注解，异常处理增强
    - 1.0.0: 初始版本发布
"""

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams


# -----------------------------------------------------------------------------
# 配置层 Configuration Layer - 所有常量和配置集中管理
# -----------------------------------------------------------------------------
class AnalysisConfig:
    """数据分析系统全局配置类

    集中管理所有硬编码常量、阈值参数、可视化样式、文件路径等，
    便于统一维护和修改。
    """

    RANDOM_SEED: int = 42

    DATA_CONFIG: Dict[str, Union[int, float]] = {
        "default_records": 10000,
        "student_count": 500,
        "course_count": 50,
        "history_days": 180,
        "missing_value_count": 100,
        "duplicate_count": 100,
    }

    CLEANING_THRESHOLDS: Dict[str, Union[int, float]] = {
        "min_duration": 1,
        "max_duration": 1440,
    }

    VISUALIZATION_STYLES: Dict[str, Union[Tuple[int, int], List[str], int, str]] = {
        "figure_size_large": (14, 7),
        "figure_size_square": (10, 10),
        "dpi": 300,
        "colors": {
            "primary": "#2E86AB",
            "success": "#3F7D20",
            "danger": "#F24236",
            "warning": "#FF6B6B",
            "info": "#4ECDC4",
        },
        "font_sizes": {"title": 16, "label": 12, "legend": 12, "pie_text": 14},
        "color_palette": ["#FF6B6B", "#4ECDC4"],
    }

    FILE_PATHS: Dict[str, str] = {
        "daily_trend_image": "daily_trend.png",
        "completion_rate_image": "completion_rate.png",
        "log_file": "education_analysis.log",
        "output_dir": "output",
    }

    LOGGING_CONFIG: Dict[str, Union[str, int]] = {
        "level": logging.INFO,
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "date_format": "%Y-%m-%d %H:%M:%S",
    }

    CHINESE_FONTS: List[str] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]


# -----------------------------------------------------------------------------
# 工具层 Utility Layer - 通用工具函数、日志配置、异常处理
# -----------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    """配置并初始化日志系统

    同时支持控制台输出和文件输出，采用标准logging模块替代print语句。

    Returns:
        logging.Logger: 配置完成的日志记录器实例

    Example:
        >>> logger = setup_logging()
        >>> logger.info("数据分析开始")
    """
    config = AnalysisConfig.LOGGING_CONFIG
    log_path = Path(AnalysisConfig.FILE_PATHS["log_file"])

    logging.basicConfig(
        level=config["level"],
        format=config["format"],
        datefmt=config["date_format"],
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    logger = logging.getLogger(__name__)
    return logger


def setup_matplotlib_chinese() -> None:
    """配置Matplotlib中文显示支持

    设置中文字体并解决负号显示问题，确保图表中文正常显示。
    """
    rcParams["font.sans-serif"] = AnalysisConfig.CHINESE_FONTS
    rcParams["axes.unicode_minus"] = False


def ensure_directory(file_path: str) -> Path:
    """确保文件所在目录存在，不存在则自动创建

    Args:
        file_path: 待检查的文件路径

    Returns:
        Path: 标准化后的路径对象

    Raises:
        OSError: 目录创建失败时抛出异常
    """
    path = Path(file_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def validate_dataframe(
    df: pd.DataFrame, required_columns: List[str], context: str = ""
) -> bool:
    """验证DataFrame是否包含必需的列且非空

    Args:
        df: 待验证的DataFrame
        required_columns: 必须存在的列名列表
        context: 验证上下文描述，用于日志信息

    Returns:
        bool: 验证通过返回True

    Raises:
        ValueError: 验证失败时抛出异常
    """
    if df is None or df.empty:
        raise ValueError(f"{context}: 数据为空")

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{context}: 缺少必需列: {missing_cols}")

    return True


logger = setup_logging()
setup_matplotlib_chinese()


# -----------------------------------------------------------------------------
# 数据层 Data Layer - 数据生成、清洗、验证相关功能
# -----------------------------------------------------------------------------
def generate_sample_data(
    n_records: Optional[int] = None,
    student_count: Optional[int] = None,
    course_count: Optional[int] = None,
    history_days: Optional[int] = None,
) -> pd.DataFrame:
    """生成模拟的在线教育学习行为数据

    支持自定义参数生成符合真实场景的学习数据，包含异常值、缺失值和重复数据。

    Args:
        n_records: 总记录数，默认使用配置值
        student_count: 学员数量，默认使用配置值
        course_count: 课程数量，默认使用配置值
        history_days: 历史数据天数范围，默认使用配置值

    Returns:
        pd.DataFrame: 包含学习行为数据的DataFrame，列包括：
            - 学员ID: 学生标识
            - 课程ID: 课程标识
            - 学习时长: 学习分钟数（含异常值）
            - 完成状态: 0=未完成, 1=已完成
            - 学习日期: 学习发生日期

    Example:
        >>> df = generate_sample_data(n_records=5000, student_count=200)
        >>> print(df.shape)
    """
    np.random.seed(AnalysisConfig.RANDOM_SEED)
    import random

    random.seed(AnalysisConfig.RANDOM_SEED)

    config = AnalysisConfig.DATA_CONFIG
    n_records = n_records or config["default_records"]
    student_count = student_count or config["student_count"]
    course_count = course_count or config["course_count"]
    history_days = history_days or config["history_days"]

    logger.info(f"开始生成模拟数据: {n_records}条记录, {student_count}名学员, {course_count}门课程")

    student_ids = [f"STU_{i:04d}" for i in range(1, student_count + 1)]
    course_ids = [f"COURSE_{i:03d}" for i in range(1, course_count + 1)]

    end_date = datetime.now()
    start_date = end_date - timedelta(days=history_days)
    date_range = [start_date + timedelta(days=x) for x in range(history_days)]

    normal_count = int(n_records * 0.85)
    zero_count = int(n_records * 0.08)
    extreme_count = int(n_records * 0.07)

    data = {
        "学员ID": np.random.choice(student_ids, n_records),
        "课程ID": np.random.choice(course_ids, n_records),
        "学习时长": np.concatenate([
            np.random.randint(1, 120, normal_count),
            np.zeros(zero_count),
            np.random.randint(1441, 2880, extreme_count),
        ]),
        "完成状态": np.random.choice([0, 1], n_records, p=[0.35, 0.65]),
        "学习日期": np.random.choice(date_range, n_records),
    }

    df = pd.DataFrame(data)

    df.loc[np.random.choice(df.index, 100), "学习时长"] = np.nan
    df.loc[np.random.choice(df.index, 50), "学员ID"] = np.nan
    df = pd.concat([df, df.sample(100)], ignore_index=True)

    logger.info(f"模拟数据生成完成，共{len(df)}条记录")
    return df


def clean_data(
    df: pd.DataFrame,
    min_duration: Optional[int] = None,
    max_duration: Optional[int] = None,
) -> pd.DataFrame:
    """清洗在线教育学习行为数据

    执行完整的数据清洗流程：去重、处理缺失值、过滤异常时长、标准化格式。

    Args:
        df: 原始学习行为数据DataFrame
        min_duration: 最小有效学习时长（分钟），默认使用配置值
        max_duration: 最大有效学习时长（分钟），默认使用配置值

    Returns:
        pd.DataFrame: 清洗后的标准化数据

    Raises:
        ValueError: 输入数据验证失败时抛出

    Example:
        >>> raw_df = generate_sample_data()
        >>> clean_df = clean_data(raw_df)
        >>> print(f"清洗后保留: {len(clean_df)}条记录")
    """
    try:
        validate_dataframe(df, ["学员ID", "课程ID", "学习时长", "学习日期", "完成状态"], "数据清洗")
    except ValueError as e:
        logger.error(f"数据清洗前置验证失败: {e}")
        raise

    thresholds = AnalysisConfig.CLEANING_THRESHOLDS
    min_duration = min_duration or thresholds["min_duration"]
    max_duration = max_duration or thresholds["max_duration"]

    logger.info("=" * 60)
    logger.info("数据清洗开始...")
    logger.info("=" * 60)

    original_count = len(df)
    logger.info(f"原始数据记录数：{original_count}")

    df_clean = df.drop_duplicates()
    duplicate_removed = original_count - len(df_clean)
    logger.info(f"移除重复记录：{duplicate_removed} 条")

    missing_before = df_clean.isnull().any(axis=1).sum()
    df_clean = df_clean.dropna(subset=["学员ID", "课程ID", "学习时长", "学习日期", "完成状态"])
    missing_removed = missing_before - df_clean.isnull().any(axis=1).sum()
    logger.info(f"移除缺失值记录：{missing_removed} 条")

    invalid_duration_mask = (df_clean["学习时长"] < min_duration) | (df_clean["学习时长"] > max_duration)
    invalid_duration = invalid_duration_mask.sum()
    df_clean = df_clean[~invalid_duration_mask]
    logger.info(f"移除异常学习时长记录：{invalid_duration} 条")

    df_clean["学习日期"] = pd.to_datetime(df_clean["学习日期"], errors="coerce")
    invalid_date = df_clean["学习日期"].isnull().sum()
    df_clean = df_clean.dropna(subset=["学习日期"])
    logger.info(f"移除无效日期记录：{invalid_date} 条")

    df_clean["完成状态"] = df_clean["完成状态"].astype(int)
    df_clean["学习时长"] = df_clean["学习时长"].astype(float)

    final_count = len(df_clean)
    retention_rate = final_count / original_count

    logger.info("-" * 60)
    logger.info(f"清洗后有效数据记录数：{final_count}")
    logger.info(f"数据清洗完成，共移除：{original_count - final_count} 条无效记录")
    logger.info(f"数据保留率：{retention_rate:.2%}")
    logger.info("=" * 60)

    return df_clean


# -----------------------------------------------------------------------------
# 分析层 Analysis Layer - 周/日维度统计分析
# -----------------------------------------------------------------------------
def weekly_analysis(df_clean: pd.DataFrame) -> pd.DataFrame:
    """按自然周进行学习数据统计分析

    Args:
        df_clean: 清洗后的学习行为数据

    Returns:
        pd.DataFrame: 周维度统计结果，包含列：
            - 年份, 周数, 周标识
            - 总学习时长(分钟), 有效学习人次
            - 平均学习时长(分钟), 完成课程数

    Raises:
        ValueError: 输入数据验证失败时抛出
    """
    try:
        validate_dataframe(df_clean, ["学习日期", "学习时长", "完成状态"], "周维度分析")
    except ValueError as e:
        logger.error(f"周维度分析前置验证失败: {e}")
        raise

    logger.info("开始周维度统计分析...")

    df = df_clean.copy()
    df["年份"] = df["学习日期"].dt.year
    df["周数"] = df["学习日期"].dt.isocalendar().week
    df["周标识"] = df["学习日期"].dt.to_period("W").astype(str)

    weekly_stats = df.groupby(["年份", "周数", "周标识"]).agg({
        "学习时长": ["sum", "count", "mean"],
        "完成状态": "sum",
    }).round(2)

    weekly_stats.columns = ["总学习时长(分钟)", "有效学习人次", "平均学习时长(分钟)", "完成课程数"]
    weekly_stats = weekly_stats.reset_index()
    weekly_stats = weekly_stats.sort_values(["年份", "周数"])

    logger.info("\n" + "=" * 60)
    logger.info("周维度统计结果：")
    logger.info("=" * 60)
    stats_str = weekly_stats[["周标识", "总学习时长(分钟)", "有效学习人次", "平均学习时长(分钟)"]].to_string(index=False)
    for line in stats_str.split("\n"):
        logger.info(line)
    logger.info("=" * 60)

    return weekly_stats


def daily_analysis(df_clean: pd.DataFrame) -> pd.DataFrame:
    """按自然日进行学习数据统计分析

    Args:
        df_clean: 清洗后的学习行为数据

    Returns:
        pd.DataFrame: 日维度统计结果，包含列：
            - 日期
            - 总学习时长(分钟), 有效学习人次, 完成课程数

    Raises:
        ValueError: 输入数据验证失败时抛出
    """
    try:
        validate_dataframe(df_clean, ["学习日期", "学习时长", "完成状态"], "日维度分析")
    except ValueError as e:
        logger.error(f"日维度分析前置验证失败: {e}")
        raise

    logger.info("开始日维度统计分析...")

    daily_stats = df_clean.groupby(df_clean["学习日期"].dt.date).agg({
        "学习时长": ["sum", "count"],
        "完成状态": "sum",
    }).round(2)

    daily_stats.columns = ["总学习时长(分钟)", "有效学习人次", "完成课程数"]
    daily_stats = daily_stats.reset_index()
    daily_stats = daily_stats.rename(columns={"学习日期": "日期"})
    daily_stats["日期"] = pd.to_datetime(daily_stats["日期"])
    daily_stats = daily_stats.sort_values("日期")

    logger.info("\n" + "=" * 60)
    logger.info("日维度统计结果（前20条）：")
    logger.info("=" * 60)
    stats_str = daily_stats[["日期", "总学习时长(分钟)", "有效学习人次"]].head(20).to_string(index=False)
    for line in stats_str.split("\n"):
        logger.info(line)
    logger.info("=" * 60)

    return daily_stats


# -----------------------------------------------------------------------------
# 可视化层 Visualization Layer - 图表绘制、样式管理
# -----------------------------------------------------------------------------
def _apply_visual_style(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    style_config: Optional[Dict] = None,
) -> None:
    """为图表应用统一的可视化样式

    Args:
        ax: Matplotlib坐标轴对象
        title: 图表标题
        xlabel: X轴标签
        ylabel: Y轴标签
        style_config: 自定义样式配置，覆盖默认配置
    """
    styles = AnalysisConfig.VISUALIZATION_STYLES
    config = style_config or {}

    ax.set_title(
        title,
        fontsize=config.get("title_fontsize", styles["font_sizes"]["title"]),
        pad=20,
    )
    ax.set_xlabel(xlabel, fontsize=styles["font_sizes"]["label"])
    ax.set_ylabel(ylabel, fontsize=styles["font_sizes"]["label"])
    ax.grid(True, linestyle="--", alpha=0.7)


def plot_daily_trend(
    daily_stats: pd.DataFrame,
    save_path: Optional[str] = None,
    show_annotations: bool = True,
) -> Optional[plt.Figure]:
    """绘制每日学习时长趋势折线图

    Args:
        daily_stats: 日维度统计结果数据
        save_path: 图表保存路径，默认使用配置路径
        show_annotations: 是否显示峰值/谷值标注

    Returns:
        plt.Figure: 生成的图表对象，失败时返回None

    Raises:
        ValueError: 输入数据验证失败时抛出
    """
    try:
        validate_dataframe(daily_stats, ["日期", "总学习时长(分钟)"], "趋势图绘制")
    except ValueError as e:
        logger.error(f"趋势图绘制前置验证失败: {e}")
        raise

    save_path = save_path or AnalysisConfig.FILE_PATHS["daily_trend_image"]

    try:
        save_path = str(ensure_directory(save_path))
        logger.info(f"开始绘制每日学习时长趋势图，保存至: {save_path}")

        styles = AnalysisConfig.VISUALIZATION_STYLES
        colors = styles["colors"]

        fig, ax = plt.subplots(figsize=styles["figure_size_large"])

        ax.plot(
            daily_stats["日期"],
            daily_stats["总学习时长(分钟)"],
            marker="o",
            linestyle="-",
            linewidth=2,
            markersize=4,
            color=colors["primary"],
            label="总学习时长",
        )

        if show_annotations and len(daily_stats) > 0:
            max_idx = daily_stats["总学习时长(分钟)"].idxmax()
            min_idx = daily_stats["总学习时长(分钟)"].idxmin()

            max_date = daily_stats.loc[max_idx, "日期"]
            max_value = daily_stats.loc[max_idx, "总学习时长(分钟)"]
            min_date = daily_stats.loc[min_idx, "日期"]
            min_value = daily_stats.loc[min_idx, "总学习时长(分钟)"]

            ax.annotate(
                f"峰值\n{max_value:.0f}分钟",
                xy=(max_date, max_value),
                xytext=(10, 30),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.3", fc=colors["danger"], alpha=0.8),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
            )

            ax.annotate(
                f"谷值\n{min_value:.0f}分钟",
                xy=(min_date, min_value),
                xytext=(10, -40),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.3", fc=colors["success"], alpha=0.8),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
            )

        _apply_visual_style(ax, "每日总学习时长变化趋势", "学习日期", "总学习时长（分钟）")

        plt.xticks(rotation=45)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y-%m-%d"))
        ax.legend(fontsize=styles["font_sizes"]["legend"])

        plt.tight_layout()
        plt.savefig(save_path, dpi=styles["dpi"], bbox_inches="tight")
        logger.info(f"每日学习时长趋势图已成功保存至：{save_path}")

        return fig

    except Exception as e:
        logger.error(f"绘制每日学习时长趋势图失败: {str(e)}", exc_info=True)
        return None


def plot_completion_rate(
    df_clean: pd.DataFrame,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """绘制课程完成率饼图

    Args:
        df_clean: 清洗后的学习行为数据
        save_path: 图表保存路径，默认使用配置路径

    Returns:
        plt.Figure: 生成的图表对象，失败时返回None

    Raises:
        ValueError: 输入数据验证失败时抛出
    """
    try:
        validate_dataframe(df_clean, ["完成状态"], "完成率饼图绘制")
    except ValueError as e:
        logger.error(f"完成率饼图绘制前置验证失败: {e}")
        raise

    save_path = save_path or AnalysisConfig.FILE_PATHS["completion_rate_image"]

    try:
        save_path = str(ensure_directory(save_path))
        logger.info(f"开始绘制课程完成率饼图，保存至: {save_path}")

        styles = AnalysisConfig.VISUALIZATION_STYLES

        fig, ax = plt.subplots(figsize=styles["figure_size_square"])

        completion_counts = df_clean["完成状态"].value_counts().sort_index()
        labels = ["未完成", "已完成"]
        sizes = completion_counts.values

        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=styles["color_palette"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": styles["font_sizes"]["pie_text"]},
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )

        ax.set_title("课程完成率分布", fontsize=18, pad=20)
        ax.legend(
            wedges,
            labels,
            title="完成状态",
            loc="center left",
            bbox_to_anchor=(1, 0, 0.5, 1),
            fontsize=styles["font_sizes"]["legend"],
        )
        ax.axis("equal")

        plt.tight_layout()
        plt.savefig(save_path, dpi=styles["dpi"], bbox_inches="tight")
        logger.info(f"课程完成率饼图已成功保存至：{save_path}")

        return fig

    except Exception as e:
        logger.error(f"绘制课程完成率饼图失败: {str(e)}", exc_info=True)
        return None


# -----------------------------------------------------------------------------
# 业务层 Business Layer - 业务指标计算、分析报告生成
# -----------------------------------------------------------------------------
def _calculate_trend_metrics(daily_stats: pd.DataFrame) -> Dict[str, Union[float, str]]:
    """计算趋势相关的业务指标

    Args:
        daily_stats: 日维度统计数据

    Returns:
        Dict: 包含趋势指标的字典
    """
    daily_stats["移动平均7天"] = daily_stats["总学习时长(分钟)"].rolling(7).mean()

    if len(daily_stats) > 30:
        trend_value = daily_stats["移动平均7天"].iloc[-1] - daily_stats["移动平均7天"].iloc[-30]
        if trend_value > 0:
            trend = "上升"
        elif trend_value < 0:
            trend = "下降"
        else:
            trend = "平稳"
    else:
        trend = "平稳"

    daily_stats["星期几"] = daily_stats["日期"].dt.dayofweek
    weekend_mask = daily_stats["星期几"].isin([5, 6])
    weekend_learning = daily_stats[weekend_mask]["总学习时长(分钟)"].mean()
    weekday_learning = daily_stats[~weekend_mask]["总学习时长(分钟)"].mean()

    return {
        "trend": trend,
        "weekend_avg": weekend_learning,
        "weekday_avg": weekday_learning,
    }


def _calculate_core_metrics(
    weekly_stats: pd.DataFrame, df_clean: pd.DataFrame
) -> Dict[str, float]:
    """计算核心业务指标

    Args:
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的原始数据

    Returns:
        Dict: 包含核心指标的字典
    """
    avg_weekly_duration = weekly_stats["平均学习时长(分钟)"].mean()
    completion_rate = df_clean["完成状态"].mean()
    activity_level = (
        "较高水平"
        if weekly_stats["有效学习人次"].tail(4).mean() > weekly_stats["有效学习人次"].head(4).mean()
        else "波动状态"
    )

    return {
        "avg_weekly_duration": avg_weekly_duration,
        "completion_rate": completion_rate,
        "activity_level": activity_level,
    }


def business_analysis(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
) -> str:
    """生成完整的业务分析报告

    分离计算逻辑和文本生成逻辑，提高代码可维护性。

    Args:
        daily_stats: 日维度统计结果
        weekly_stats: 周维度统计结果
        df_clean: 清洗后的学习行为数据

    Returns:
        str: 格式化的业务分析报告文本

    Raises:
        ValueError: 输入数据验证失败时抛出
    """
    logger.info("开始生成业务分析报告...")

    trend_metrics = _calculate_trend_metrics(daily_stats)
    core_metrics = _calculate_core_metrics(weekly_stats, df_clean)

    weekend_higher = trend_metrics["weekend_avg"] > trend_metrics["weekday_avg"]
    weekend_behavior = (
        "更倾向于利用空闲时间进行学习"
        if weekend_higher
        else "主要在工作日进行系统性学习"
    )

    analysis_result = f"""
    ============================================================
    业务分析报告
    ============================================================

    一、每日学习时长趋势图分析结论：
    ------------------------------------------------------------

    1. 总体趋势：
       - 最近一个月学习时长趋势：{trend_metrics['trend']}
       - 7天移动平均显示：整体学习活跃度保持{core_metrics['activity_level']}

    2. 学员学习行为规律：
       - 工作日日均学习时长：{trend_metrics['weekday_avg']:.0f}分钟
       - 周末日均学习时长：{trend_metrics['weekend_avg']:.0f}分钟
       - 周末学习活跃度：{'高于' if weekend_higher else '低于'}工作日，
         说明学员{weekend_behavior}

    3. 平台运营特征：
       - 学习时长存在明显的周度波动规律
       - 峰值日期通常对应平台活动或新课程上线
       - 谷值日期通常出现在节假日前后

    ------------------------------------------------------------
    二、课程完成率饼图优缺点分析：
    ------------------------------------------------------------

    饼图展示课程完成率的优点：
    1. 直观易懂：通过扇形面积大小，一眼就能看出已完成和未完成的比例关系
    2. 占比清晰：百分比标注使各部分占比一目了然
    3. 视觉效果好：色彩区分度高，适合汇报和展示

    饼图展示课程完成率的缺点：
    1. 无法展示细分维度：不能按课程类型、学员群体、时间段等进行细分展示
    2. 缺乏趋势对比：只能展示某一时刻的静态状态，无法反映完成率随时间的变化
    3. 信息量有限：仅能展示两个类别（已完成/未完成），难以展示更多维度信息
    4. 当比例接近时，难以准确判断哪个扇形更大

    ------------------------------------------------------------
    三、在线教育学习行为优化建议：
    ------------------------------------------------------------

    基于本次数据分析结果，提出以下优化建议：

    1. 学习时长优化：
       - 当前平均单次学习时长约为 {core_metrics['avg_weekly_duration']:.1f} 分钟，建议设置45-60分钟的
         学习提醒，帮助学员建立良好的学习节奏
       - 针对学习时长短的学员，可以推送个性化的学习计划和激励机制

    2. 完成率提升：
       - 当前课程整体完成率为 {core_metrics['completion_rate']:.1%}，建议：
         * 优化课程内容结构，降低学习门槛
         * 增加学习进度提醒和激励徽章系统
         * 建立学习社群，促进学员间互动

    3. 运营策略建议：
       - 根据周度学习规律，在学习低谷期推送学习提醒和优惠活动
       - 在周末推出特色学习内容，满足学员在空闲时间的学习需求
       - 针对课程完成率较低的课程，进行内容评估和优化

    4. 数据驱动决策：
       - 建立持续的数据监控体系
       - 针对不同学员群体进行细分分析
       - A/B测试不同的学习激励机制
    ============================================================
    """

    logger.info(analysis_result)
    return analysis_result


# -----------------------------------------------------------------------------
# 主入口 Main Entry - 可独立调用的工作流函数
# -----------------------------------------------------------------------------
def run_data_pipeline(
    n_records: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行完整的数据处理流水线

    可独立调用：仅完成数据生成和清洗统计，不生成可视化图表

    Args:
        n_records: 生成数据记录数，可选

    Returns:
        Tuple: (清洗后数据, 周统计数据, 日统计数据)
    """
    logger.info("=" * 70)
    logger.info("执行数据处理流水线...")
    logger.info("=" * 70)

    df = generate_sample_data(n_records)
    df_clean = clean_data(df)
    weekly_stats = weekly_analysis(df_clean)
    daily_stats = daily_analysis(df_clean)

    return df_clean, weekly_stats, daily_stats


def run_visualization_pipeline(
    daily_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
    output_dir: Optional[str] = None,
) -> Tuple[Optional[plt.Figure], Optional[plt.Figure]]:
    """执行可视化图表生成流水线

    可独立调用：仅基于已统计数据生成图表

    Args:
        daily_stats: 日维度统计数据
        df_clean: 清洗后数据
        output_dir: 自定义输出目录

    Returns:
        Tuple: (趋势图对象, 饼图对象)
    """
    logger.info("=" * 70)
    logger.info("执行可视化流水线...")
    logger.info("=" * 70)

    if output_dir:
        daily_path = os.path.join(output_dir, AnalysisConfig.FILE_PATHS["daily_trend_image"])
        pie_path = os.path.join(output_dir, AnalysisConfig.FILE_PATHS["completion_rate_image"])
    else:
        daily_path = None
        pie_path = None

    fig1 = plot_daily_trend(daily_stats, daily_path)
    fig2 = plot_completion_rate(df_clean, pie_path)

    return fig1, fig2


def run_full_analysis(
    n_records: Optional[int] = None,
    output_dir: Optional[str] = None,
    show_plots: bool = True,
) -> Dict[str, Union[pd.DataFrame, str]]:
    """执行完整的数据分析流程

    主入口函数，整合所有步骤，支持自定义参数。

    Args:
        n_records: 自定义生成数据记录数
        output_dir: 自定义输出目录
        show_plots: 是否显示图表窗口

    Returns:
        Dict: 包含所有分析结果的字典
    """
    logger.info("=" * 70)
    logger.info("在线教育学习行为数据分析系统 v2.0.0")
    logger.info("=" * 70)

    df_clean, weekly_stats, daily_stats = run_data_pipeline(n_records)
    fig1, fig2 = run_visualization_pipeline(daily_stats, df_clean, output_dir)
    analysis_report = business_analysis(daily_stats, weekly_stats, df_clean)

    if show_plots:
        plt.show()

    logger.info("\n" + "=" * 70)
    logger.info("数据分析完成！所有结果已生成。")
    logger.info("=" * 70)

    return {
        "clean_data": df_clean,
        "weekly_stats": weekly_stats,
        "daily_stats": daily_stats,
        "analysis_report": analysis_report,
    }


def main() -> None:
    """程序主入口

    快速启动默认配置的完整分析流程。
    """
    run_full_analysis()


if __name__ == "__main__":
    main()
