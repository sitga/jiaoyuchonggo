"""
在线教育学习行为数据分析系统 - 可视化层模块

本模块负责各类图表的生成和保存，包括趋势图、饼图等，
提供标准化的可视化接口和样式配置。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8
"""

import logging
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any, List

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from config import config, VisualizationConfig

logger = logging.getLogger(__name__)


class VisualizationError(Exception):
    """可视化异常"""
    pass


def setup_matplotlib(cfg: Optional[VisualizationConfig] = None) -> None:
    """配置Matplotlib以支持中文显示
    
    设置字体、坐标轴等全局样式配置。
    
    Args:
        cfg: 可视化配置对象，默认使用全局配置
    
    Example:
        >>> setup_matplotlib()
    """
    cfg = cfg or config.viz
    
    # 设置中文字体
    rcParams['font.sans-serif'] = cfg.font_family
    rcParams['axes.unicode_minus'] = False
    
    logger.debug(f"Matplotlib字体配置完成: {cfg.font_family}")


def validate_save_path(
    save_path: Union[str, Path],
    create_dir: bool = True
) -> Path:
    """验证并处理保存路径
    
    Args:
        save_path: 目标保存路径
        create_dir: 是否自动创建目录，默认True
    
    Returns:
        处理后的Path对象
    
    Raises:
        VisualizationError: 路径无效或无法创建
    
    Example:
        >>> path = validate_save_path('./output/chart.png')
    """
    try:
        path = Path(save_path)
        
        # 检查父目录
        parent_dir = path.parent
        if not parent_dir.exists():
            if create_dir:
                parent_dir.mkdir(parents=True, exist_ok=True)
                logger.debug(f"创建目录: {parent_dir}")
            else:
                raise VisualizationError(f"目录不存在: {parent_dir}")
        
        # 检查文件扩展名
        valid_extensions = ['.png', '.jpg', '.jpeg', '.pdf', '.svg', '.eps']
        if path.suffix.lower() not in valid_extensions:
            logger.warning(f"不常见的文件扩展名: {path.suffix}，建议使用.png或.pdf")
        
        return path
        
    except Exception as e:
        raise VisualizationError(f"路径验证失败: {str(e)}") from e


def save_figure(
    fig: Figure,
    save_path: Union[str, Path],
    dpi: Optional[int] = None,
    bbox_inches: str = 'tight',
    **kwargs
) -> Path:
    """保存图表到文件
    
    Args:
        fig: matplotlib Figure对象
        save_path: 保存路径
        dpi: 分辨率，默认使用配置值
        bbox_inches: 边界框设置，默认'tight'
        **kwargs: 传递给savefig的其他参数
    
    Returns:
        保存的文件路径
    
    Raises:
        VisualizationError: 保存失败
    
    Example:
        >>> save_figure(fig, './output/chart.png')
    """
    try:
        cfg = config.viz
        dpi = dpi or cfg.dpi
        
        # 验证路径
        path = validate_save_path(save_path)
        
        # 保存图表
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
        logger.info(f"图表已保存至: {path}")
        
        return path
        
    except Exception as e:
        logger.error(f"保存图表失败: {str(e)}")
        raise VisualizationError(f"保存图表时发生错误: {str(e)}") from e


def plot_daily_trend(
    daily_stats: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    cfg: Optional[VisualizationConfig] = None,
    show_peak_valley: bool = True,
    figsize: Optional[Tuple[float, float]] = None
) -> Figure:
    """绘制每日学习时长趋势折线图
    
    绘制每日总学习时长的变化趋势，并标注峰值和谷值。
    
    Args:
        daily_stats: 日维度统计数据
        save_path: 保存路径，默认使用配置值
        cfg: 可视化配置对象，默认使用全局配置
        show_peak_valley: 是否显示峰值谷值标注，默认True
        figsize: 图表尺寸，默认使用配置值
    
    Returns:
        matplotlib Figure对象
    
    Raises:
        VisualizationError: 绘图过程中发生错误
    
    Example:
        >>> fig = plot_daily_trend(daily_stats, './output/daily_trend.png')
        >>> plt.show()
    """
    try:
        # 初始化配置
        cfg = cfg or config.viz
        setup_matplotlib(cfg)
        
        if save_path is None:
            save_path = config.paths.daily_trend_path
        
        figsize = figsize or cfg.figure_size_daily
        
        # 验证数据
        required_cols = ['日期', '总学习时长(分钟)']
        missing_cols = set(required_cols) - set(daily_stats.columns)
        if missing_cols:
            raise VisualizationError(f"缺少必需列: {missing_cols}")
        
        logger.info("开始绘制每日学习时长趋势图...")
        
        # 创建图表
        fig, ax = plt.subplots(figsize=figsize)
        
        # 确保日期格式正确
        dates = pd.to_datetime(daily_stats['日期'])
        values = daily_stats['总学习时长(分钟)']
        
        # 绘制折线图
        ax.plot(
            dates, values,
            marker='o',
            linestyle='-',
            linewidth=cfg.line_width,
            markersize=cfg.marker_size,
            color=cfg.color_primary,
            label='总学习时长'
        )
        
        # 标注峰值和谷值
        if show_peak_valley:
            max_idx = values.idxmax()
            min_idx = values.idxmin()
            
            max_date = dates.iloc[max_idx]
            max_value = values.iloc[max_idx]
            min_date = dates.iloc[min_idx]
            min_value = values.iloc[min_idx]
            
            # 标注峰值
            ax.annotate(
                f'峰值\n{max_value:.0f}分钟',
                xy=(max_date, max_value),
                xytext=(10, 30),
                textcoords='offset points',
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    fc=cfg.color_peak,
                    alpha=cfg.bbox_alpha
                ),
                arrowprops=dict(
                    arrowstyle='->',
                    connectionstyle='arc3,rad=0'
                )
            )
            
            # 标注谷值
            ax.annotate(
                f'谷值\n{min_value:.0f}分钟',
                xy=(min_date, min_value),
                xytext=(10, -40),
                textcoords='offset points',
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    fc=cfg.color_valley,
                    alpha=cfg.bbox_alpha
                ),
                arrowprops=dict(
                    arrowstyle='->',
                    connectionstyle='arc3,rad=0'
                )
            )
        
        # 设置图表标题和标签
        ax.set_title('每日总学习时长变化趋势', fontsize=16, pad=20)
        ax.set_xlabel('学习日期', fontsize=12)
        ax.set_ylabel('总学习时长（分钟）', fontsize=12)
        
        # 设置x轴日期格式
        plt.xticks(rotation=45)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m-%d'))
        
        # 添加网格
        ax.grid(True, linestyle='--', alpha=cfg.grid_alpha)
        
        # 添加图例
        ax.legend()
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_figure(fig, save_path, dpi=cfg.dpi)
        
        return fig
        
    except VisualizationError:
        raise
    except Exception as e:
        logger.error(f"绘制每日趋势图失败: {str(e)}")
        raise VisualizationError(f"绘制每日趋势图时发生错误: {str(e)}") from e


def plot_completion_rate(
    df_clean: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    cfg: Optional[VisualizationConfig] = None,
    completion_column: str = '完成状态',
    figsize: Optional[Tuple[float, float]] = None
) -> Figure:
    """绘制课程完成率饼图
    
    绘制课程完成状态的分布饼图，展示已完成和未完成的比例。
    
    Args:
        df_clean: 清洗后的学习行为数据
        save_path: 保存路径，默认使用配置值
        cfg: 可视化配置对象，默认使用全局配置
        completion_column: 完成状态列名，默认'完成状态'
        figsize: 图表尺寸，默认使用配置值
    
    Returns:
        matplotlib Figure对象
    
    Raises:
        VisualizationError: 绘图过程中发生错误
    
    Example:
        >>> fig = plot_completion_rate(df_clean, './output/completion_rate.png')
        >>> plt.show()
    """
    try:
        # 初始化配置
        cfg = cfg or config.viz
        setup_matplotlib(cfg)
        
        if save_path is None:
            save_path = config.paths.completion_rate_path
        
        figsize = figsize or cfg.figure_size_pie
        
        # 验证数据
        if completion_column not in df_clean.columns:
            raise VisualizationError(f"缺少完成状态列: {completion_column}")
        
        logger.info("开始绘制课程完成率饼图...")
        
        # 计算完成率
        completion_counts = df_clean[completion_column].value_counts().sort_index()
        labels = ['未完成', '已完成']
        sizes = completion_counts.values
        colors = [cfg.color_incomplete, cfg.color_complete]
        
        # 创建图表
        fig, ax = plt.subplots(figsize=figsize)
        
        # 绘制饼图
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 14},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        )
        
        # 设置标题
        ax.set_title('课程完成率分布', fontsize=18, pad=20)
        
        # 添加图例
        ax.legend(
            wedges,
            labels,
            title="完成状态",
            loc="center left",
            bbox_to_anchor=(1, 0, 0.5, 1),
            fontsize=12
        )
        
        # 保证饼图为圆形
        ax.axis('equal')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_figure(fig, save_path, dpi=cfg.dpi)
        
        return fig
        
    except VisualizationError:
        raise
    except Exception as e:
        logger.error(f"绘制完成率饼图失败: {str(e)}")
        raise VisualizationError(f"绘制完成率饼图时发生错误: {str(e)}") from e


def plot_weekly_comparison(
    weekly_stats: pd.DataFrame,
    save_path: Union[str, Path],
    cfg: Optional[VisualizationConfig] = None,
    figsize: Optional[Tuple[float, float]] = None
) -> Figure:
    """绘制周维度对比柱状图
    
    绘制每周学习时长和学习人次的对比图。
    
    Args:
        weekly_stats: 周维度统计数据
        save_path: 保存路径
        cfg: 可视化配置对象，默认使用全局配置
        figsize: 图表尺寸，默认(14, 8)
    
    Returns:
        matplotlib Figure对象
    
    Example:
        >>> fig = plot_weekly_comparison(weekly_stats, './output/weekly.png')
    """
    try:
        cfg = cfg or config.viz
        setup_matplotlib(cfg)
        
        figsize = figsize or (14, 8)
        
        # 验证数据
        required_cols = ['周标识', '总学习时长(分钟)', '有效学习人次']
        missing_cols = set(required_cols) - set(weekly_stats.columns)
        if missing_cols:
            raise VisualizationError(f"缺少必需列: {missing_cols}")
        
        logger.info("开始绘制周维度对比图...")
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        x = range(len(weekly_stats))
        x_labels = weekly_stats['周标识'].tolist()
        
        # 绘制总学习时长
        ax1.bar(x, weekly_stats['总学习时长(分钟)'], color=cfg.color_primary, alpha=0.7)
        ax1.set_title('每周总学习时长', fontsize=14)
        ax1.set_ylabel('时长（分钟）')
        ax1.set_xticks(x[::2])  # 每隔一个显示标签避免拥挤
        ax1.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), 2)], rotation=45)
        ax1.grid(True, linestyle='--', alpha=cfg.grid_alpha)
        
        # 绘制有效学习人次
        ax2.bar(x, weekly_stats['有效学习人次'], color=cfg.color_complete, alpha=0.7)
        ax2.set_title('每周有效学习人次', fontsize=14)
        ax2.set_ylabel('人次')
        ax2.set_xlabel('周标识')
        ax2.set_xticks(x[::2])
        ax2.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), 2)], rotation=45)
        ax2.grid(True, linestyle='--', alpha=cfg.grid_alpha)
        
        plt.tight_layout()
        
        # 保存图表
        save_figure(fig, save_path, dpi=cfg.dpi)
        
        return fig
        
    except Exception as e:
        logger.error(f"绘制周维度对比图失败: {str(e)}")
        raise VisualizationError(f"绘制周维度对比图时发生错误: {str(e)}") from e


def create_summary_dashboard(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
    save_path: Union[str, Path],
    cfg: Optional[VisualizationConfig] = None
) -> Figure:
    """创建综合分析仪表板
    
    将多个图表组合成一个综合仪表板。
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的原始数据
        save_path: 保存路径
        cfg: 可视化配置对象，默认使用全局配置
    
    Returns:
        matplotlib Figure对象
    
    Example:
        >>> fig = create_summary_dashboard(daily_stats, weekly_stats, df_clean, './output/dashboard.png')
    """
    try:
        cfg = cfg or config.viz
        setup_matplotlib(cfg)
        
        logger.info("开始创建综合分析仪表板...")
        
        # 创建2x2子图布局
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # 子图1: 每日趋势
        ax1 = fig.add_subplot(gs[0, :])
        dates = pd.to_datetime(daily_stats['日期'])
        ax1.plot(dates, daily_stats['总学习时长(分钟)'], 
                color=cfg.color_primary, linewidth=cfg.line_width)
        ax1.set_title('每日学习时长趋势', fontsize=14, fontweight='bold')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('总学习时长（分钟）')
        ax1.grid(True, linestyle='--', alpha=cfg.grid_alpha)
        
        # 子图2: 周学习时长
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.bar(range(len(weekly_stats)), weekly_stats['总学习时长(分钟)'],
               color=cfg.color_primary, alpha=0.7)
        ax2.set_title('每周学习时长', fontsize=12)
        ax2.set_ylabel('时长（分钟）')
        ax2.set_xticks(range(0, len(weekly_stats), max(1, len(weekly_stats)//6)))
        
        # 子图3: 完成率
        ax3 = fig.add_subplot(gs[1, 1])
        completion_counts = df_clean['完成状态'].value_counts().sort_index()
        colors = [cfg.color_incomplete, cfg.color_complete]
        ax3.pie(completion_counts.values, labels=['未完成', '已完成'],
               colors=colors, autopct='%1.1f%%', startangle=90)
        ax3.set_title('课程完成率分布', fontsize=12)
        
        fig.suptitle('在线教育学习行为分析仪表板', fontsize=16, fontweight='bold', y=0.98)
        
        # 保存图表
        save_figure(fig, save_path, dpi=cfg.dpi)
        
        return fig
        
    except Exception as e:
        logger.error(f"创建仪表板失败: {str(e)}")
        raise VisualizationError(f"创建综合分析仪表板时发生错误: {str(e)}") from e
