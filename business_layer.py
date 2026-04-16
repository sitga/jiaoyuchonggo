"""
在线教育学习行为数据分析系统 - 业务层模块

本模块负责业务逻辑处理和分析报告生成，整合分析层和可视化层的结果，
输出业务洞察和优化建议。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8
"""

import logging
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

import pandas as pd

from config import config, AnalysisConfig
from analysis_layer import (
    calculate_trend_metrics,
    calculate_completion_stats,
    find_peaks_and_valleys,
    get_summary_statistics
)

logger = logging.getLogger(__name__)


class BusinessAnalysisError(Exception):
    """业务分析异常"""
    pass


@dataclass
class TrendAnalysisResult:
    """趋势分析结果数据类
    
    Attributes:
        trend_direction: 趋势方向 ('上升'/'下降'/'平稳')
        trend_value: 趋势变化值
        weekday_avg: 工作日平均学习时长
        weekend_avg: 周末平均学习时长
        is_weekend_higher: 周末学习时长是否高于工作日
        learning_pattern: 学习行为模式描述
    """
    trend_direction: str
    trend_value: float
    weekday_avg: float
    weekend_avg: float
    is_weekend_higher: bool
    
    @property
    def learning_pattern(self) -> str:
        """生成学习行为模式描述"""
        if self.is_weekend_higher:
            return "学员更倾向于利用空闲时间进行学习"
        else:
            return "学员主要在工作日进行系统性学习"
    
    @property
    def activity_level(self) -> str:
        """生成活跃度水平描述"""
        if self.trend_direction == '上升':
            return "较高水平"
        elif self.trend_direction == '下降':
            return "下降趋势"
        else:
            return "波动状态"


@dataclass
class CompletionAnalysisResult:
    """完成率分析结果数据类
    
    Attributes:
        completion_rate: 整体完成率
        completed_count: 已完成数量
        incomplete_count: 未完成数量
        total_count: 总记录数
    """
    completion_rate: float
    completed_count: int
    incomplete_count: int
    total_count: int
    
    @property
    def completion_percentage(self) -> str:
        """返回格式化的完成率百分比"""
        return f"{self.completion_rate:.1%}"


@dataclass
class BusinessInsights:
    """业务洞察结果数据类
    
    整合所有分析结果，提供完整的业务洞察。
    
    Attributes:
        trend_result: 趋势分析结果
        completion_result: 完成率分析结果
        avg_weekly_duration: 平均每周学习时长
        summary_stats: 综合统计摘要
    """
    trend_result: TrendAnalysisResult
    completion_result: CompletionAnalysisResult
    avg_weekly_duration: float
    summary_stats: Dict[str, Any]


def analyze_trends(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    cfg: Optional[AnalysisConfig] = None
) -> TrendAnalysisResult:
    """分析学习行为趋势
    
    计算趋势方向、工作日/周末对比等关键指标。
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        cfg: 分析配置对象，默认使用全局配置
    
    Returns:
        TrendAnalysisResult对象
    
    Raises:
        BusinessAnalysisError: 分析过程中发生错误
    
    Example:
        >>> trend = analyze_trends(daily_stats, weekly_stats)
        >>> print(f"趋势: {trend.trend_direction}")
    """
    try:
        cfg = cfg or config.analysis
        
        logger.info("开始趋势分析...")
        
        # 计算趋势指标
        trend_metrics = calculate_trend_metrics(
            daily_stats,
            rolling_window=cfg.rolling_window,
            trend_compare_days=cfg.trend_compare_days
        )
        
        result = TrendAnalysisResult(
            trend_direction=trend_metrics['trend_direction'],
            trend_value=trend_metrics['trend_value'],
            weekday_avg=trend_metrics['weekday_avg'],
            weekend_avg=trend_metrics['weekend_avg'],
            is_weekend_higher=trend_metrics['is_weekend_higher']
        )
        
        logger.info(f"趋势分析完成: {result.trend_direction}")
        return result
        
    except Exception as e:
        logger.error(f"趋势分析失败: {str(e)}")
        raise BusinessAnalysisError(f"趋势分析时发生错误: {str(e)}") from e


def analyze_completion(
    df_clean: pd.DataFrame,
    completion_column: str = '完成状态'
) -> CompletionAnalysisResult:
    """分析课程完成率
    
    计算整体完成率和相关统计指标。
    
    Args:
        df_clean: 清洗后的学习行为数据
        completion_column: 完成状态列名，默认'完成状态'
    
    Returns:
        CompletionAnalysisResult对象
    
    Raises:
        BusinessAnalysisError: 分析过程中发生错误
    
    Example:
        >>> completion = analyze_completion(df_clean)
        >>> print(f"完成率: {completion.completion_percentage}")
    """
    try:
        logger.info("开始完成率分析...")
        
        stats = calculate_completion_stats(df_clean, completion_column)
        
        result = CompletionAnalysisResult(
            completion_rate=stats['completion_rate'],
            completed_count=stats['completed_count'],
            incomplete_count=stats['incomplete_count'],
            total_count=stats['total_count']
        )
        
        logger.info(f"完成率分析完成: {result.completion_percentage}")
        return result
        
    except Exception as e:
        logger.error(f"完成率分析失败: {str(e)}")
        raise BusinessAnalysisError(f"完成率分析时发生错误: {str(e)}") from e


def generate_business_insights(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame
) -> BusinessInsights:
    """生成综合业务洞察
    
    整合趋势分析、完成率分析等，生成完整的业务洞察。
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的学习行为数据
    
    Returns:
        BusinessInsights对象
    
    Example:
        >>> insights = generate_business_insights(daily_stats, weekly_stats, df_clean)
        >>> print(insights.trend_result.learning_pattern)
    """
    try:
        logger.info("开始生成综合业务洞察...")
        
        # 趋势分析
        trend_result = analyze_trends(daily_stats, weekly_stats)
        
        # 完成率分析
        completion_result = analyze_completion(df_clean)
        
        # 计算平均每周学习时长
        avg_weekly_duration = weekly_stats['平均学习时长(分钟)'].mean()
        
        # 获取综合统计摘要
        summary_stats = get_summary_statistics(df_clean)
        
        insights = BusinessInsights(
            trend_result=trend_result,
            completion_result=completion_result,
            avg_weekly_duration=avg_weekly_duration,
            summary_stats=summary_stats
        )
        
        logger.info("综合业务洞察生成完成")
        return insights
        
    except Exception as e:
        logger.error(f"生成业务洞察失败: {str(e)}")
        raise BusinessAnalysisError(f"生成业务洞察时发生错误: {str(e)}") from e


def generate_trend_analysis_text(insights: BusinessInsights) -> str:
    """生成趋势分析文本报告
    
    Args:
        insights: 业务洞察对象
    
    Returns:
        趋势分析文本
    """
    trend = insights.trend_result
    
    text = f"""
    一、每日学习时长趋势图分析结论：
    ------------------------------------------------------------
    
    1. 总体趋势：
       - 最近一个月学习时长趋势：{trend.trend_direction}
       - 7天移动平均显示：整体学习活跃度保持{trend.activity_level}
    
    2. 学员学习行为规律：
       - 工作日日均学习时长：{trend.weekday_avg:.0f}分钟
       - 周末日均学习时长：{trend.weekend_avg:.0f}分钟
       - 周末学习活跃度：{'高于' if trend.is_weekend_higher else '低于'}工作日，
         说明{trend.learning_pattern}
    
    3. 平台运营特征：
       - 学习时长存在明显的周度波动规律
       - 峰值日期通常对应平台活动或新课程上线
       - 谷值日期通常出现在节假日前后
    """
    return text


def generate_chart_analysis_text() -> str:
    """生成图表分析文本报告
    
    Returns:
        图表优缺点分析文本
    """
    text = """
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
    """
    return text


def generate_recommendations_text(insights: BusinessInsights) -> str:
    """生成优化建议文本报告
    
    Args:
        insights: 业务洞察对象
    
    Returns:
        优化建议文本
    """
    cfg = config.analysis
    avg_duration = insights.avg_weekly_duration
    completion_rate = insights.completion_result.completion_rate
    
    text = f"""
    ------------------------------------------------------------
    三、在线教育学习行为优化建议：
    ------------------------------------------------------------
    
    基于本次数据分析结果，提出以下优化建议：
    
    1. 学习时长优化：
       - 当前平均单次学习时长约为 {avg_duration:.1f} 分钟，建议设置{cfg.optimal_duration_min}-{cfg.optimal_duration_max}分钟的
         学习提醒，帮助学员建立良好的学习节奏
       - 针对学习时长短的学员，可以推送个性化的学习计划和激励机制
    
    2. 完成率提升：
       - 当前课程整体完成率为 {completion_rate:.1%}，建议：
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
    """
    return text


def generate_business_analysis_report(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
    insights: Optional[BusinessInsights] = None
) -> str:
    """生成完整的业务分析报告
    
    整合所有分析结果，生成格式化的业务分析报告。
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的学习行为数据
        insights: 预计算的业务洞察对象，如未提供则自动计算
    
    Returns:
        完整的业务分析报告文本
    
    Raises:
        BusinessAnalysisError: 报告生成过程中发生错误
    
    Example:
        >>> report = generate_business_analysis_report(daily_stats, weekly_stats, df_clean)
        >>> print(report)
    """
    try:
        logger.info("开始生成业务分析报告...")
        
        # 如果没有提供insights，则自动计算
        if insights is None:
            insights = generate_business_insights(daily_stats, weekly_stats, df_clean)
        
        # 生成报告各部分
        report_parts = [
            "=" * 60,
            "业务分析报告",
            "=" * 60,
            "",
            generate_trend_analysis_text(insights),
            generate_chart_analysis_text(),
            generate_recommendations_text(insights),
            "=" * 60,
        ]
        
        report = "\n".join(report_parts)
        
        # 输出报告
        logger.info("业务分析报告生成完成")
        print(report)
        
        return report
        
    except Exception as e:
        logger.error(f"生成业务分析报告失败: {str(e)}")
        raise BusinessAnalysisError(f"生成业务分析报告时发生错误: {str(e)}") from e


def export_report_to_file(
    report: str,
    file_path: str,
    encoding: str = 'utf-8'
) -> None:
    """将业务分析报告导出到文件
    
    Args:
        report: 报告文本内容
        file_path: 目标文件路径
        encoding: 文件编码，默认'utf-8'
    
    Raises:
        BusinessAnalysisError: 导出失败
    
    Example:
        >>> export_report_to_file(report, './output/analysis_report.txt')
    """
    try:
        from pathlib import Path
        
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding=encoding) as f:
            f.write(report)
        
        logger.info(f"业务分析报告已导出到: {path}")
        
    except Exception as e:
        logger.error(f"导出报告失败: {str(e)}")
        raise BusinessAnalysisError(f"导出业务分析报告时发生错误: {str(e)}") from e
