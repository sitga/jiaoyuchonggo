"""
可视化层模块 - 提供数据可视化功能

该模块包含：
- 每日学习趋势图绘制器
- 课程完成率饼图绘制器
- 可视化样式配置

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.figure import Figure
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, Union
import os

from config import VisualConfig, PathConfig
from logger import LoggerMixin


class ChartStyleManager:
    """图表样式管理器"""
    
    def __init__(self, visual_config: Optional[VisualConfig] = None):
        """
        初始化样式管理器
        
        Args:
            visual_config: 可视化配置
        """
        self.visual_config = visual_config or VisualConfig()
        self._setup_matplotlib()
    
    def _setup_matplotlib(self) -> None:
        """配置Matplotlib支持中文显示"""
        rcParams['font.sans-serif'] = self.visual_config.font_sans_serif
        rcParams['axes.unicode_minus'] = self.visual_config.axes_unicode_minus
    
    def apply_style(self, ax: plt.Axes) -> None:
        """
        应用统一样式到坐标轴
        
        Args:
            ax: matplotlib坐标轴对象
        """
        ax.grid(
            True, 
            linestyle=self.visual_config.grid_linestyle, 
            alpha=self.visual_config.grid_alpha
        )


class DailyTrendPlotter(LoggerMixin):
    """每日学习趋势图绘制器"""
    
    def __init__(
        self,
        visual_config: Optional[VisualConfig] = None,
        path_config: Optional[PathConfig] = None
    ):
        """
        初始化绘制器
        
        Args:
            visual_config: 可视化配置
            path_config: 路径配置
        """
        self.visual_config = visual_config or VisualConfig()
        self.path_config = path_config or PathConfig()
        self.style_manager = ChartStyleManager(visual_config)
    
    def plot(
        self,
        daily_stats: pd.DataFrame,
        save_path: Optional[str] = None,
        show_plot: bool = False
    ) -> Figure:
        """
        绘制每日学习时长趋势折线图
        
        Args:
            daily_stats: 日维度统计数据框
            save_path: 保存路径，默认使用配置值
            show_plot: 是否显示图表
            
        Returns:
            Figure: matplotlib图形对象
            
        Raises:
            ValueError: 当输入数据不合法时抛出
            
        Example:
            >>> plotter = DailyTrendPlotter()
            >>> fig = plotter.plot(daily_stats, save_path='./output/trend.png')
        """
        self._validate_input(daily_stats)
        
        save_path = save_path or self._get_default_save_path()
        
        fig, ax = plt.subplots(figsize=self.visual_config.figure_size_daily_trend)
        
        self._plot_line(ax, daily_stats)
        
        self._annotate_peaks(ax, daily_stats)
        
        self._setup_axes(ax, daily_stats)
        
        self.style_manager.apply_style(ax)
        
        ax.legend()
        plt.tight_layout()
        
        self._save_figure(fig, save_path)
        
        if show_plot:
            plt.show()
        
        return fig
    
    def _validate_input(self, daily_stats: pd.DataFrame) -> None:
        """
        验证输入数据
        
        Args:
            daily_stats: 待验证的数据框
        """
        if daily_stats is None or daily_stats.empty:
            raise ValueError("输入数据不能为空")
        
        required_columns = ['日期', '总学习时长(分钟)']
        missing_columns = set(required_columns) - set(daily_stats.columns)
        
        if missing_columns:
            raise ValueError(f"输入数据缺少必需列: {missing_columns}")
    
    def _get_default_save_path(self) -> str:
        """
        获取默认保存路径
        
        Returns:
            str: 默认保存路径
        """
        output_dir = Path(self.path_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return str(output_dir / self.path_config.daily_trend_filename)
    
    def _plot_line(self, ax: plt.Axes, daily_stats: pd.DataFrame) -> None:
        """
        绘制折线图
        
        Args:
            ax: 坐标轴对象
            daily_stats: 日维度统计数据
        """
        dates = pd.to_datetime(daily_stats['日期'])
        values = daily_stats['总学习时长(分钟)']
        
        ax.plot(
            dates, 
            values,
            marker='o',
            linestyle='-',
            linewidth=self.visual_config.line_width,
            markersize=self.visual_config.marker_size,
            color=self.visual_config.line_color,
            label='总学习时长'
        )
    
    def _annotate_peaks(self, ax: plt.Axes, daily_stats: pd.DataFrame) -> None:
        """
        标注峰值和谷值
        
        Args:
            ax: 坐标轴对象
            daily_stats: 日维度统计数据
        """
        max_idx = daily_stats['总学习时长(分钟)'].idxmax()
        min_idx = daily_stats['总学习时长(分钟)'].idxmin()
        
        dates = pd.to_datetime(daily_stats['日期'])
        
        max_date = dates.loc[max_idx]
        max_value = daily_stats.loc[max_idx, '总学习时长(分钟)']
        min_date = dates.loc[min_idx]
        min_value = daily_stats.loc[min_idx, '总学习时长(分钟)']
        
        ax.annotate(
            f'峰值\n{max_value:.0f}分钟',
            xy=(max_date, max_value),
            xytext=(10, 30),
            textcoords='offset points',
            bbox=dict(
                boxstyle='round,pad=0.3', 
                fc=self.visual_config.peak_color, 
                alpha=0.8
            ),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
        )
        
        ax.annotate(
            f'谷值\n{min_value:.0f}分钟',
            xy=(min_date, min_value),
            xytext=(10, -40),
            textcoords='offset points',
            bbox=dict(
                boxstyle='round,pad=0.3', 
                fc=self.visual_config.valley_color, 
                alpha=0.8
            ),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
        )
    
    def _setup_axes(self, ax: plt.Axes, daily_stats: pd.DataFrame) -> None:
        """
        设置坐标轴
        
        Args:
            ax: 坐标轴对象
            daily_stats: 日维度统计数据
        """
        ax.set_title(
            '每日总学习时长变化趋势', 
            fontsize=self.visual_config.title_fontsize, 
            pad=20
        )
        ax.set_xlabel('学习日期', fontsize=self.visual_config.label_fontsize)
        ax.set_ylabel('总学习时长（分钟）', fontsize=self.visual_config.label_fontsize)
        
        plt.xticks(rotation=45)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m-%d'))
    
    def _save_figure(self, fig: Figure, save_path: str) -> None:
        """
        保存图表
        
        Args:
            fig: 图形对象
            save_path: 保存路径
        """
        try:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            
            fig.savefig(save_path, dpi=self.visual_config.dpi, bbox_inches='tight')
            self.logger.info(f"\n每日学习时长趋势图已保存至：{save_path}")
        except Exception as e:
            self.logger.error(f"保存图表失败: {e}")
            raise


class CompletionRatePlotter(LoggerMixin):
    """课程完成率饼图绘制器"""
    
    def __init__(
        self,
        visual_config: Optional[VisualConfig] = None,
        path_config: Optional[PathConfig] = None
    ):
        """
        初始化绘制器
        
        Args:
            visual_config: 可视化配置
            path_config: 路径配置
        """
        self.visual_config = visual_config or VisualConfig()
        self.path_config = path_config or PathConfig()
        self.style_manager = ChartStyleManager(visual_config)
    
    def plot(
        self,
        df: pd.DataFrame,
        save_path: Optional[str] = None,
        show_plot: bool = False
    ) -> Figure:
        """
        绘制课程完成率饼图
        
        Args:
            df: 清洗后的数据框
            save_path: 保存路径
            show_plot: 是否显示图表
            
        Returns:
            Figure: matplotlib图形对象
            
        Example:
            >>> plotter = CompletionRatePlotter()
            >>> fig = plotter.plot(df_clean)
        """
        self._validate_input(df)
        
        save_path = save_path or self._get_default_save_path()
        
        completion_counts = df['完成状态'].value_counts().sort_index()
        sizes = completion_counts.values
        
        fig, ax = plt.subplots(figsize=self.visual_config.figure_size_pie)
        
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=self.visual_config.pie_labels,
            colors=self.visual_config.pie_colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': self.visual_config.text_fontsize},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        )
        
        ax.set_title(
            '课程完成率分布', 
            fontsize=self.visual_config.title_fontsize, 
            pad=20
        )
        
        ax.legend(
            wedges,
            self.visual_config.pie_labels,
            title="完成状态",
            loc="center left",
            bbox_to_anchor=(1, 0, 0.5, 1),
            fontsize=self.visual_config.label_fontsize
        )
        
        ax.axis('equal')
        plt.tight_layout()
        
        self._save_figure(fig, save_path)
        
        if show_plot:
            plt.show()
        
        return fig
    
    def _validate_input(self, df: pd.DataFrame) -> None:
        """验证输入数据"""
        if df is None or df.empty:
            raise ValueError("输入数据不能为空")
        
        if '完成状态' not in df.columns:
            raise ValueError("输入数据缺少'完成状态'列")
    
    def _get_default_save_path(self) -> str:
        """获取默认保存路径"""
        output_dir = Path(self.path_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return str(output_dir / self.path_config.completion_rate_filename)
    
    def _save_figure(self, fig: Figure, save_path: str) -> None:
        """保存图表"""
        try:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            
            fig.savefig(save_path, dpi=self.visual_config.dpi, bbox_inches='tight')
            self.logger.info(f"课程完成率饼图已保存至：{save_path}")
        except Exception as e:
            self.logger.error(f"保存图表失败: {e}")
            raise


def plot_daily_trend(
    daily_stats: pd.DataFrame, 
    save_path: str = 'daily_trend.png'
) -> Figure:
    """
    绘制每日学习时长趋势图的便捷函数
    
    Args:
        daily_stats: 日维度统计数据
        save_path: 保存路径
        
    Returns:
        Figure: 图形对象
    """
    plotter = DailyTrendPlotter()
    return plotter.plot(daily_stats, save_path=save_path)


def plot_completion_rate(
    df: pd.DataFrame, 
    save_path: str = 'completion_rate.png'
) -> Figure:
    """
    绘制课程完成率饼图的便捷函数
    
    Args:
        df: 清洗后的数据框
        save_path: 保存路径
        
    Returns:
        Figure: 图形对象
    """
    plotter = CompletionRatePlotter()
    return plotter.plot(df, save_path=save_path)
