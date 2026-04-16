"""
分析层模块 - 提供数据统计分析功能

该模块包含：
- 周维度分析器类
- 日维度分析器类
- 统计计算工具

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import pandas as pd
from typing import Optional, Dict, Any

from config import AnalysisConfig
from logger import LoggerMixin


class WeeklyAnalyzer(LoggerMixin):
    """周维度分析器类"""
    
    def __init__(self, analysis_config: Optional[AnalysisConfig] = None):
        """
        初始化周维度分析器
        
        Args:
            analysis_config: 分析配置
        """
        self.analysis_config = analysis_config or AnalysisConfig()
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        按自然周进行学习数据统计
        
        Args:
            df: 清洗后的数据框，必须包含'学习日期'、'学习时长'、'完成状态'列
            
        Returns:
            pd.DataFrame: 周维度统计结果
            
        Raises:
            ValueError: 当输入数据缺少必需列时抛出
            
        Example:
            >>> analyzer = WeeklyAnalyzer()
            >>> weekly_stats = analyzer.analyze(df_clean)
        """
        self._validate_input(df)
        
        df_work = df.copy()
        
        df_work['年份'] = df_work['学习日期'].dt.year
        df_work['周数'] = df_work['学习日期'].dt.isocalendar().week
        df_work['周标识'] = df_work['学习日期'].dt.to_period('W').astype(str)
        
        weekly_stats = df_work.groupby(['年份', '周数', '周标识']).agg({
            '学习时长': ['sum', 'count', 'mean'],
            '完成状态': 'sum'
        }).round(2)
        
        weekly_stats.columns = [
            '总学习时长(分钟)', 
            '有效学习人次', 
            '平均学习时长(分钟)', 
            '完成课程数'
        ]
        weekly_stats = weekly_stats.reset_index()
        
        weekly_stats = weekly_stats.sort_values(['年份', '周数'])
        
        self._log_results(weekly_stats)
        
        return weekly_stats
    
    def _validate_input(self, df: pd.DataFrame) -> None:
        """
        验证输入数据
        
        Args:
            df: 待验证的数据框
            
        Raises:
            ValueError: 当验证失败时抛出
        """
        required_columns = ['学习日期', '学习时长', '完成状态']
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            raise ValueError(f"输入数据缺少必需列: {missing_columns}")
        
        if df.empty:
            raise ValueError("输入数据不能为空")
    
    def _log_results(self, weekly_stats: pd.DataFrame) -> None:
        """
        输出统计结果日志
        
        Args:
            weekly_stats: 周维度统计结果
        """
        self.logger.info("\n" + self.analysis_config.display_separator)
        self.logger.info("周维度统计结果：")
        self.logger.info(self.analysis_config.display_separator)
        
        display_columns = ['周标识', '总学习时长(分钟)', '有效学习人次', '平均学习时长(分钟)']
        self.logger.info(
            weekly_stats[display_columns].to_string(index=False)
        )
        self.logger.info(self.analysis_config.display_separator)


class DailyAnalyzer(LoggerMixin):
    """日维度分析器类"""
    
    def __init__(self, analysis_config: Optional[AnalysisConfig] = None):
        """
        初始化日维度分析器
        
        Args:
            analysis_config: 分析配置
        """
        self.analysis_config = analysis_config or AnalysisConfig()
    
    def analyze(
        self, 
        df: pd.DataFrame, 
        display_rows: int = 20
    ) -> pd.DataFrame:
        """
        按学习日期进行学习数据统计
        
        Args:
            df: 清洗后的数据框
            display_rows: 显示的行数，默认20
            
        Returns:
            pd.DataFrame: 日维度统计结果
            
        Raises:
            ValueError: 当输入数据缺少必需列时抛出
            
        Example:
            >>> analyzer = DailyAnalyzer()
            >>> daily_stats = analyzer.analyze(df_clean)
        """
        self._validate_input(df)
        
        daily_stats = df.groupby(df['学习日期'].dt.date).agg({
            '学习时长': ['sum', 'count'],
            '完成状态': 'sum'
        }).round(2)
        
        daily_stats.columns = ['总学习时长(分钟)', '有效学习人次', '完成课程数']
        daily_stats = daily_stats.reset_index()
        daily_stats = daily_stats.rename(columns={'学习日期': '日期'})
        daily_stats = daily_stats.sort_values('日期')
        
        self._log_results(daily_stats, display_rows)
        
        return daily_stats
    
    def _validate_input(self, df: pd.DataFrame) -> None:
        """
        验证输入数据
        
        Args:
            df: 待验证的数据框
        """
        required_columns = ['学习日期', '学习时长', '完成状态']
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            raise ValueError(f"输入数据缺少必需列: {missing_columns}")
        
        if df.empty:
            raise ValueError("输入数据不能为空")
    
    def _log_results(self, daily_stats: pd.DataFrame, display_rows: int) -> None:
        """
        输出统计结果日志
        
        Args:
            daily_stats: 日维度统计结果
            display_rows: 显示行数
        """
        self.logger.info("\n" + self.analysis_config.display_separator)
        self.logger.info(f"日维度统计结果（前{display_rows}条）：")
        self.logger.info(self.analysis_config.display_separator)
        
        display_columns = ['日期', '总学习时长(分钟)', '有效学习人次']
        self.logger.info(
            daily_stats[display_columns].head(display_rows).to_string(index=False)
        )
        self.logger.info(self.analysis_config.display_separator)
    
    def calculate_trend_metrics(
        self, 
        daily_stats: pd.DataFrame,
        rolling_window: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        计算趋势指标
        
        Args:
            daily_stats: 日维度统计结果
            rolling_window: 移动平均窗口大小
            
        Returns:
            Dict[str, Any]: 趋势指标字典
        """
        rolling_window = rolling_window or self.analysis_config.rolling_window
        
        daily_stats = daily_stats.copy()
        daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
        daily_stats['移动平均'] = daily_stats['总学习时长(分钟)'].rolling(rolling_window).mean()
        daily_stats['星期几'] = daily_stats['日期'].dt.dayofweek
        
        weekend_mask = daily_stats['星期几'].isin(self.analysis_config.weekend_days)
        weekend_learning = daily_stats[weekend_mask]['总学习时长(分钟)'].mean()
        weekday_learning = daily_stats[~weekend_mask]['总学习时长(分钟)'].mean()
        
        max_idx = daily_stats['总学习时长(分钟)'].idxmax()
        min_idx = daily_stats['总学习时长(分钟)'].idxmin()
        
        return {
            'weekend_learning': weekend_learning,
            'weekday_learning': weekday_learning,
            'peak_date': daily_stats.loc[max_idx, '日期'],
            'peak_value': daily_stats.loc[max_idx, '总学习时长(分钟)'],
            'valley_date': daily_stats.loc[min_idx, '日期'],
            'valley_value': daily_stats.loc[min_idx, '总学习时长(分钟)'],
            'daily_stats_with_metrics': daily_stats
        }


def weekly_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    周维度统计的便捷函数
    
    Args:
        df: 清洗后的数据框
        
    Returns:
        pd.DataFrame: 周维度统计结果
    """
    analyzer = WeeklyAnalyzer()
    return analyzer.analyze(df)


def daily_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    日维度统计的便捷函数
    
    Args:
        df: 清洗后的数据框
        
    Returns:
        pd.DataFrame: 日维度统计结果
    """
    analyzer = DailyAnalyzer()
    return analyzer.analyze(df)
