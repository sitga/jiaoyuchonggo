"""
在线教育学习行为数据分析系统 - 主入口模块

该模块提供：
- 统一的主执行入口
- 模块化的分析流程
- 可独立调用的子功能

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16

快速上手说明:
    # 完整执行流程
    >>> from education_analysis import main
    >>> results = main()
    
    # 仅生成数据
    >>> from education_analysis import generate_data_only
    >>> df = generate_data_only(n_records=5000)
    
    # 仅清洗数据
    >>> from education_analysis import clean_data_only
    >>> df_clean = clean_data_only(df)
    
    # 仅执行统计分析
    >>> from education_analysis import analyze_only
    >>> weekly_stats, daily_stats = analyze_only(df_clean)
    
    # 仅生成可视化
    >>> from education_analysis import visualize_only
    >>> visualize_only(daily_stats, df_clean)
"""

import matplotlib.pyplot as plt
from typing import Dict, Any, Optional, Tuple

from config import Config, DEFAULT_CONFIG
from logger import setup_logger, get_logger
from data_layer import DataGenerator, DataCleaner, generate_sample_data, clean_data
from analysis_layer import WeeklyAnalyzer, DailyAnalyzer, weekly_analysis, daily_analysis
from visualization_layer import DailyTrendPlotter, CompletionRatePlotter
from business_layer import BusinessAnalyzer, business_analysis


class EducationAnalysisPipeline:
    """在线教育数据分析流水线"""
    
    def __init__(self, config: Optional[Config] = None):
        """
        初始化分析流水线
        
        Args:
            config: 配置对象，默认使用DEFAULT_CONFIG
        """
        self.config = config or DEFAULT_CONFIG
        self.logger = setup_logger(
            'education_analysis',
            self.config.log,
            self.config.path
        )
        
        self.data_generator = DataGenerator(self.config.data, self.config.analysis)
        self.data_cleaner = DataCleaner(self.config.clean, self.config.analysis)
        self.weekly_analyzer = WeeklyAnalyzer(self.config.analysis)
        self.daily_analyzer = DailyAnalyzer(self.config.analysis)
        self.daily_trend_plotter = DailyTrendPlotter(self.config.visual, self.config.path)
        self.completion_rate_plotter = CompletionRatePlotter(self.config.visual, self.config.path)
        self.business_analyzer = BusinessAnalyzer(self.config.analysis)
    
    def generate_data(
        self,
        n_records: Optional[int] = None,
        n_students: Optional[int] = None,
        n_courses: Optional[int] = None
    ) -> Any:
        """
        生成模拟数据
        
        Args:
            n_records: 记录数量
            n_students: 学员数量
            n_courses: 课程数量
            
        Returns:
            pd.DataFrame: 生成的数据框
        """
        self.logger.info("=" * 70)
        self.logger.info("在线教育学习行为数据分析系统")
        self.logger.info("=" * 70)
        self.logger.info("\n[1/7] 生成模拟学习行为数据...")
        
        return self.data_generator.generate_sample_data(
            n_records=n_records,
            n_students=n_students,
            n_courses=n_courses
        )
    
    def clean_data(self, df: Any) -> Any:
        """
        清洗数据
        
        Args:
            df: 原始数据框
            
        Returns:
            pd.DataFrame: 清洗后的数据框
        """
        self.logger.info("\n[2/7] 执行数据清洗...")
        return self.data_cleaner.clean_data(df)
    
    def analyze_weekly(self, df: Any) -> Any:
        """
        周维度统计分析
        
        Args:
            df: 清洗后的数据框
            
        Returns:
            pd.DataFrame: 周维度统计结果
        """
        self.logger.info("\n[3/7] 周维度统计分析...")
        return self.weekly_analyzer.analyze(df)
    
    def analyze_daily(self, df: Any) -> Any:
        """
        日维度统计分析
        
        Args:
            df: 清洗后的数据框
            
        Returns:
            pd.DataFrame: 日维度统计结果
        """
        self.logger.info("\n[4/7] 日维度统计分析...")
        return self.daily_analyzer.analyze(df)
    
    def plot_daily_trend(
        self, 
        daily_stats: Any,
        save_path: Optional[str] = None,
        show_plot: bool = False
    ) -> Any:
        """
        绘制每日学习时长趋势图
        
        Args:
            daily_stats: 日维度统计数据
            save_path: 保存路径
            show_plot: 是否显示图表
            
        Returns:
            Figure: 图形对象
        """
        self.logger.info("\n[5/7] 绘制每日学习时长趋势图...")
        return self.daily_trend_plotter.plot(
            daily_stats, 
            save_path=save_path,
            show_plot=show_plot
        )
    
    def plot_completion_rate(
        self,
        df: Any,
        save_path: Optional[str] = None,
        show_plot: bool = False
    ) -> Any:
        """
        绘制课程完成率饼图
        
        Args:
            df: 清洗后的数据框
            save_path: 保存路径
            show_plot: 是否显示图表
            
        Returns:
            Figure: 图形对象
        """
        self.logger.info("\n[6/7] 绘制课程完成率饼图...")
        return self.completion_rate_plotter.plot(
            df,
            save_path=save_path,
            show_plot=show_plot
        )
    
    def generate_business_report(
        self,
        daily_stats: Any,
        weekly_stats: Any,
        df_clean: Any
    ) -> str:
        """
        生成业务分析报告
        
        Args:
            daily_stats: 日维度统计数据
            weekly_stats: 周维度统计数据
            df_clean: 清洗后的原始数据
            
        Returns:
            str: 业务分析报告
        """
        self.logger.info("\n[7/7] 输出业务分析报告...")
        return self.business_analyzer.analyze(daily_stats, weekly_stats, df_clean)
    
    def run_full_analysis(
        self,
        n_records: Optional[int] = None,
        show_plots: bool = True
    ) -> Dict[str, Any]:
        """
        执行完整的分析流程
        
        Args:
            n_records: 记录数量
            show_plots: 是否显示图表
            
        Returns:
            Dict[str, Any]: 包含所有分析结果的字典
        """
        df = self.generate_data(n_records=n_records)
        df_clean = self.clean_data(df)
        weekly_stats = self.analyze_weekly(df_clean)
        daily_stats = self.analyze_daily(df_clean)
        
        self.plot_daily_trend(daily_stats, show_plot=False)
        self.plot_completion_rate(df_clean, show_plot=False)
        
        report = self.generate_business_report(daily_stats, weekly_stats, df_clean)
        
        if show_plots:
            plt.show()
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("数据分析完成！所有结果已生成。")
        self.logger.info("=" * 70)
        
        return {
            'raw_data': df,
            'clean_data': df_clean,
            'weekly_stats': weekly_stats,
            'daily_stats': daily_stats,
            'report': report
        }


def main() -> Dict[str, Any]:
    """
    主执行函数
    
    执行完整的在线教育学习行为数据分析流程
    
    Returns:
        Dict[str, Any]: 包含所有分析结果的字典，包括：
            - raw_data: 原始数据
            - clean_data: 清洗后数据
            - weekly_stats: 周维度统计
            - daily_stats: 日维度统计
            - report: 业务分析报告
            
    Example:
        >>> results = main()
        >>> print(results['clean_data'].shape)
    """
    pipeline = EducationAnalysisPipeline()
    return pipeline.run_full_analysis(show_plots=True)


def generate_data_only(
    n_records: int = 10000,
    n_students: int = 500,
    n_courses: int = 50
) -> Any:
    """
    仅生成模拟数据
    
    Args:
        n_records: 记录数量
        n_students: 学员数量
        n_courses: 课程数量
        
    Returns:
        pd.DataFrame: 生成的数据框
        
    Example:
        >>> df = generate_data_only(n_records=5000)
    """
    pipeline = EducationAnalysisPipeline()
    return pipeline.generate_data(n_records, n_students, n_courses)


def clean_data_only(df: Any) -> Any:
    """
    仅清洗数据
    
    Args:
        df: 原始数据框
        
    Returns:
        pd.DataFrame: 清洗后的数据框
        
    Example:
        >>> df_clean = clean_data_only(df)
    """
    pipeline = EducationAnalysisPipeline()
    return pipeline.clean_data(df)


def analyze_only(df_clean: Any) -> Tuple[Any, Any]:
    """
    仅执行统计分析
    
    Args:
        df_clean: 清洗后的数据框
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (周维度统计, 日维度统计)
        
    Example:
        >>> weekly_stats, daily_stats = analyze_only(df_clean)
    """
    pipeline = EducationAnalysisPipeline()
    weekly_stats = pipeline.analyze_weekly(df_clean)
    daily_stats = pipeline.analyze_daily(df_clean)
    return weekly_stats, daily_stats


def visualize_only(
    daily_stats: Any,
    df_clean: Any,
    show_plots: bool = True
) -> Tuple[Any, Any]:
    """
    仅生成可视化图表
    
    Args:
        daily_stats: 日维度统计数据
        df_clean: 清洗后的数据框
        show_plots: 是否显示图表
        
    Returns:
        Tuple[Figure, Figure]: (趋势图对象, 饼图对象)
        
    Example:
        >>> fig1, fig2 = visualize_only(daily_stats, df_clean)
    """
    pipeline = EducationAnalysisPipeline()
    fig1 = pipeline.plot_daily_trend(daily_stats, show_plot=False)
    fig2 = pipeline.plot_completion_rate(df_clean, show_plot=False)
    
    if show_plots:
        plt.show()
    
    return fig1, fig2


if __name__ == "__main__":
    main()
