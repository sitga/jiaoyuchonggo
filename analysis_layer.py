"""
在线教育学习行为数据分析系统 - 分析层模块

本模块负责各类统计分析计算，包括周维度统计、日维度统计、
趋势分析等，提供标准化的统计指标计算接口。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8
"""

import logging
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from config import config, AnalysisConfig

logger = logging.getLogger(__name__)


class AnalysisError(Exception):
    """统计分析异常"""
    pass


def weekly_analysis(
    df_clean: pd.DataFrame,
    date_column: str = '学习日期',
    duration_column: str = '学习时长',
    completion_column: str = '完成状态'
) -> pd.DataFrame:
    """按自然周进行学习数据统计
    
    根据学习日期按周分组，计算每周的总学习时长、有效学习人次、
    平均学习时长和完成课程数等指标。
    
    Args:
        df_clean: 清洗后的学习行为数据
        date_column: 日期列名，默认'学习日期'
        duration_column: 学习时长列名，默认'学习时长'
        completion_column: 完成状态列名，默认'完成状态'
    
    Returns:
        周维度统计结果DataFrame，包含以下列：
        - 年份: 统计年份
        - 周数: ISO周数
        - 周标识: 周期间标识字符串
        - 总学习时长(分钟): 该周总学习时长
        - 有效学习人次: 该周学习记录数
        - 平均学习时长(分钟): 该周平均学习时长
        - 完成课程数: 该周完成课程总数
    
    Raises:
        AnalysisError: 分析过程中发生错误或输入数据无效
    
    Example:
        >>> weekly_stats = weekly_analysis(df_clean)
        >>> print(weekly_stats[['周标识', '总学习时长(分钟)']].head())
    """
    try:
        # 数据验证
        required_cols = [date_column, duration_column, completion_column]
        missing_cols = set(required_cols) - set(df_clean.columns)
        if missing_cols:
            raise AnalysisError(f"缺少必需列: {missing_cols}")
        
        logger.info("开始周维度统计分析...")
        
        # 创建工作副本
        df = df_clean.copy()
        
        # 确保日期列为datetime类型
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            df[date_column] = pd.to_datetime(df[date_column])
        
        # 添加周信息
        df['年份'] = df[date_column].dt.year
        df['周数'] = df[date_column].dt.isocalendar().week
        df['周标识'] = df[date_column].dt.to_period('W').astype(str)
        
        # 按周分组统计
        weekly_stats = df.groupby(['年份', '周数', '周标识']).agg({
            duration_column: ['sum', 'count', 'mean'],
            completion_column: 'sum'
        }).round(2)
        
        # 重置列名
        weekly_stats.columns = ['总学习时长(分钟)', '有效学习人次', '平均学习时长(分钟)', '完成课程数']
        weekly_stats = weekly_stats.reset_index()
        
        # 按时间排序
        weekly_stats = weekly_stats.sort_values(['年份', '周数']).reset_index(drop=True)
        
        logger.info(f"周维度统计完成，共 {len(weekly_stats)} 周数据")
        
        # 输出统计结果摘要
        _log_weekly_summary(weekly_stats)
        
        return weekly_stats
        
    except AnalysisError:
        raise
    except Exception as e:
        logger.error(f"周维度分析失败: {str(e)}")
        raise AnalysisError(f"周维度统计分析时发生错误: {str(e)}") from e


def _log_weekly_summary(weekly_stats: pd.DataFrame) -> None:
    """输出周维度统计摘要日志
    
    Args:
        weekly_stats: 周维度统计数据
    """
    logger.info("=" * 60)
    logger.info("周维度统计结果:")
    logger.info("=" * 60)
    
    # 格式化输出关键列
    display_cols = ['周标识', '总学习时长(分钟)', '有效学习人次', '平均学习时长(分钟)']
    summary_df = weekly_stats[display_cols].copy()
    
    for _, row in summary_df.iterrows():
        logger.info(
            f"{row['周标识']}: 总时长={row['总学习时长(分钟)']:.0f}分钟, "
            f"人次={row['有效学习人次']:.0f}, 平均={row['平均学习时长(分钟)']:.1f}分钟"
        )
    
    logger.info("=" * 60)


def daily_analysis(
    df_clean: pd.DataFrame,
    date_column: str = '学习日期',
    duration_column: str = '学习时长',
    completion_column: str = '完成状态',
    head_n: int = 20
) -> pd.DataFrame:
    """按学习日期进行学习数据统计
    
    根据学习日期按天分组，计算每天的总学习时长、有效学习人次
    和完成课程数等指标。
    
    Args:
        df_clean: 清洗后的学习行为数据
        date_column: 日期列名，默认'学习日期'
        duration_column: 学习时长列名，默认'学习时长'
        completion_column: 完成状态列名，默认'完成状态'
        head_n: 日志输出时显示的前N条记录数，默认20
    
    Returns:
        日维度统计结果DataFrame，包含以下列：
        - 日期: 学习日期
        - 总学习时长(分钟): 当日总学习时长
        - 有效学习人次: 当日学习记录数
        - 完成课程数: 当日完成课程总数
    
    Raises:
        AnalysisError: 分析过程中发生错误或输入数据无效
    
    Example:
        >>> daily_stats = daily_analysis(df_clean)
        >>> print(daily_stats[['日期', '总学习时长(分钟)']].head())
    """
    try:
        # 数据验证
        required_cols = [date_column, duration_column, completion_column]
        missing_cols = set(required_cols) - set(df_clean.columns)
        if missing_cols:
            raise AnalysisError(f"缺少必需列: {missing_cols}")
        
        logger.info("开始日维度统计分析...")
        
        # 确保日期列为datetime类型
        df = df_clean.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
            df[date_column] = pd.to_datetime(df[date_column])
        
        # 按日期分组统计
        daily_stats = df.groupby(df[date_column].dt.date).agg({
            duration_column: ['sum', 'count'],
            completion_column: 'sum'
        }).round(2)
        
        # 重置列名和索引
        daily_stats.columns = ['总学习时长(分钟)', '有效学习人次', '完成课程数']
        daily_stats = daily_stats.reset_index()
        daily_stats = daily_stats.rename(columns={date_column: '日期'})
        daily_stats = daily_stats.sort_values('日期').reset_index(drop=True)
        
        logger.info(f"日维度统计完成，共 {len(daily_stats)} 天数据")
        
        # 输出统计结果摘要
        _log_daily_summary(daily_stats, head_n)
        
        return daily_stats
        
    except AnalysisError:
        raise
    except Exception as e:
        logger.error(f"日维度分析失败: {str(e)}")
        raise AnalysisError(f"日维度统计分析时发生错误: {str(e)}") from e


def _log_daily_summary(daily_stats: pd.DataFrame, head_n: int = 20) -> None:
    """输出日维度统计摘要日志
    
    Args:
        daily_stats: 日维度统计数据
        head_n: 显示前N条记录
    """
    logger.info("=" * 60)
    logger.info(f"日维度统计结果（前{head_n}条）:")
    logger.info("=" * 60)
    
    display_cols = ['日期', '总学习时长(分钟)', '有效学习人次']
    summary_df = daily_stats[display_cols].head(head_n)
    
    for _, row in summary_df.iterrows():
        logger.info(
            f"{row['日期']}: 总时长={row['总学习时长(分钟)']:.0f}分钟, "
            f"人次={row['有效学习人次']:.0f}"
        )
    
    if len(daily_stats) > head_n:
        logger.info(f"... 共 {len(daily_stats)} 条记录")
    
    logger.info("=" * 60)


def calculate_trend_metrics(
    daily_stats: pd.DataFrame,
    rolling_window: Optional[int] = None,
    trend_compare_days: Optional[int] = None
) -> Dict[str, Any]:
    """计算趋势相关指标
    
    计算移动平均、趋势方向、工作日/周末学习时长对比等指标。
    
    Args:
        daily_stats: 日维度统计数据
        rolling_window: 移动平均窗口大小（天），默认使用配置值
        trend_compare_days: 趋势对比天数，默认使用配置值
    
    Returns:
        包含趋势指标的字典：
        - trend_direction: 趋势方向 ('上升'/'下降'/'平稳')
        - trend_value: 趋势变化值
        - weekday_avg: 工作日平均学习时长
        - weekend_avg: 周末平均学习时长
        - is_weekend_higher: 周末学习时长是否高于工作日
    
    Example:
        >>> metrics = calculate_trend_metrics(daily_stats)
        >>> print(f"趋势: {metrics['trend_direction']}")
    """
    try:
        cfg = config.analysis
        rolling_window = rolling_window or cfg.rolling_window
        trend_compare_days = trend_compare_days or cfg.trend_compare_days
        
        # 创建工作副本并确保日期格式正确
        df = daily_stats.copy()
        df['日期'] = pd.to_datetime(df['日期'])
        
        # 计算移动平均
        df['移动平均'] = df['总学习时长(分钟)'].rolling(rolling_window).mean()
        
        # 计算趋势
        if len(df) > trend_compare_days:
            recent_avg = df['移动平均'].iloc[-1]
            past_avg = df['移动平均'].iloc[-trend_compare_days]
            trend_value = recent_avg - past_avg if pd.notna(past_avg) else 0
        else:
            trend_value = 0
        
        # 判断趋势方向
        if trend_value > 0.01:
            trend_direction = '上升'
        elif trend_value < -0.01:
            trend_direction = '下降'
        else:
            trend_direction = '平稳'
        
        # 计算工作日/周末对比
        df['星期几'] = df['日期'].dt.dayofweek
        weekend_data = df[df['星期几'].isin([5, 6])]
        weekday_data = df[~df['星期几'].isin([5, 6])]
        
        weekend_avg = weekend_data['总学习时长(分钟)'].mean() if not weekend_data.empty else 0
        weekday_avg = weekday_data['总学习时长(分钟)'].mean() if not weekday_data.empty else 0
        
        return {
            'trend_direction': trend_direction,
            'trend_value': round(trend_value, 2),
            'weekday_avg': round(weekday_avg, 2),
            'weekend_avg': round(weekend_avg, 2),
            'is_weekend_higher': weekend_avg > weekday_avg,
            'rolling_window': rolling_window,
        }
        
    except Exception as e:
        logger.error(f"计算趋势指标失败: {str(e)}")
        raise AnalysisError(f"计算趋势指标时发生错误: {str(e)}") from e


def calculate_completion_stats(df_clean: pd.DataFrame, completion_column: str = '完成状态') -> Dict[str, Any]:
    """计算课程完成率统计指标
    
    Args:
        df_clean: 清洗后的学习行为数据
        completion_column: 完成状态列名，默认'完成状态'
    
    Returns:
        包含完成率统计的字典：
        - completion_rate: 整体完成率
        - completed_count: 已完成数量
        - incomplete_count: 未完成数量
        - total_count: 总记录数
    
    Example:
        >>> stats = calculate_completion_stats(df_clean)
        >>> print(f"完成率: {stats['completion_rate']:.1%}")
    """
    try:
        if completion_column not in df_clean.columns:
            raise AnalysisError(f"缺少完成状态列: {completion_column}")
        
        total_count = len(df_clean)
        completed_count = int(df_clean[completion_column].sum())
        incomplete_count = total_count - completed_count
        completion_rate = df_clean[completion_column].mean() if total_count > 0 else 0
        
        return {
            'completion_rate': completion_rate,
            'completed_count': completed_count,
            'incomplete_count': incomplete_count,
            'total_count': total_count,
        }
        
    except Exception as e:
        logger.error(f"计算完成率统计失败: {str(e)}")
        raise AnalysisError(f"计算完成率统计时发生错误: {str(e)}") from e


def find_peaks_and_valleys(
    daily_stats: pd.DataFrame,
    column: str = '总学习时长(分钟)'
) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """查找数据中的峰值和谷值
    
    Args:
        daily_stats: 日维度统计数据
        column: 要分析的列名
    
    Returns:
        (峰值记录, 谷值记录) 元组
    
    Example:
        >>> peak, valley = find_peaks_and_valleys(daily_stats)
        >>> print(f"峰值日期: {peak['日期']}")
    """
    try:
        if daily_stats.empty:
            return None, None
        
        max_idx = daily_stats[column].idxmax()
        min_idx = daily_stats[column].idxmin()
        
        peak_record = daily_stats.loc[max_idx].copy()
        valley_record = daily_stats.loc[min_idx].copy()
        
        return peak_record, valley_record
        
    except Exception as e:
        logger.error(f"查找峰值谷值失败: {str(e)}")
        raise AnalysisError(f"查找峰值和谷值时发生错误: {str(e)}") from e


def get_summary_statistics(
    df_clean: pd.DataFrame,
    duration_column: str = '学习时长',
    completion_column: str = '完成状态'
) -> Dict[str, Any]:
    """获取数据的综合统计摘要
    
    Args:
        df_clean: 清洗后的学习行为数据
        duration_column: 学习时长列名
        completion_column: 完成状态列名
    
    Returns:
        包含综合统计指标的字典
    
    Example:
        >>> summary = get_summary_statistics(df_clean)
        >>> print(f"平均学习时长: {summary['avg_duration']:.1f}分钟")
    """
    try:
        stats = {
            'total_records': len(df_clean),
            'unique_students': df_clean['学员ID'].nunique() if '学员ID' in df_clean.columns else 0,
            'unique_courses': df_clean['课程ID'].nunique() if '课程ID' in df_clean.columns else 0,
            'avg_duration': df_clean[duration_column].mean() if duration_column in df_clean.columns else 0,
            'median_duration': df_clean[duration_column].median() if duration_column in df_clean.columns else 0,
            'max_duration': df_clean[duration_column].max() if duration_column in df_clean.columns else 0,
            'min_duration': df_clean[duration_column].min() if duration_column in df_clean.columns else 0,
            'date_range': {
                'start': df_clean['学习日期'].min().strftime('%Y-%m-%d') if '学习日期' in df_clean.columns else None,
                'end': df_clean['学习日期'].max().strftime('%Y-%m-%d') if '学习日期' in df_clean.columns else None,
            } if '学习日期' in df_clean.columns else None,
        }
        
        # 合并完成率统计
        if completion_column in df_clean.columns:
            completion_stats = calculate_completion_stats(df_clean, completion_column)
            stats.update(completion_stats)
        
        return stats
        
    except Exception as e:
        logger.error(f"获取统计摘要失败: {str(e)}")
        raise AnalysisError(f"获取综合统计摘要时发生错误: {str(e)}") from e
