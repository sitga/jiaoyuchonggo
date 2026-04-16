"""
业务层模块 - 提供业务分析报告生成功能

该模块包含：
- 业务分析器类
- 趋势分析计算
- 报告生成器

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import pandas as pd
from typing import Optional, Dict, Any

from config import AnalysisConfig
from logger import LoggerMixin
from analysis_layer import DailyAnalyzer


class BusinessAnalyzer(LoggerMixin):
    """业务分析器类"""
    
    def __init__(self, analysis_config: Optional[AnalysisConfig] = None):
        """
        初始化业务分析器
        
        Args:
            analysis_config: 分析配置
        """
        self.analysis_config = analysis_config or AnalysisConfig()
        self.daily_analyzer = DailyAnalyzer(analysis_config)
    
    def analyze(
        self,
        daily_stats: pd.DataFrame,
        weekly_stats: pd.DataFrame,
        df_clean: pd.DataFrame
    ) -> str:
        """
        输出业务分析结论
        
        Args:
            daily_stats: 日维度统计数据
            weekly_stats: 周维度统计数据
            df_clean: 清洗后的原始数据
            
        Returns:
            str: 业务分析报告文本
            
        Example:
            >>> analyzer = BusinessAnalyzer()
            >>> report = analyzer.analyze(daily_stats, weekly_stats, df_clean)
        """
        trend_metrics = self.daily_analyzer.calculate_trend_metrics(daily_stats)
        
        report = self._generate_report(
            daily_stats, 
            weekly_stats, 
            df_clean, 
            trend_metrics
        )
        
        self.logger.info(report)
        
        return report
    
    def _generate_report(
        self,
        daily_stats: pd.DataFrame,
        weekly_stats: pd.DataFrame,
        df_clean: pd.DataFrame,
        trend_metrics: Dict[str, Any]
    ) -> str:
        """
        生成业务分析报告
        
        Args:
            daily_stats: 日维度统计数据
            weekly_stats: 周维度统计数据
            df_clean: 清洗后的原始数据
            trend_metrics: 趋势指标
            
        Returns:
            str: 分析报告文本
        """
        report_parts = [
            self._build_header(),
            self._build_trend_analysis(daily_stats, weekly_stats, trend_metrics),
            self._build_pie_analysis(),
            self._build_recommendations(weekly_stats, df_clean)
        ]
        
        return '\n'.join(report_parts)
    
    def _build_header(self) -> str:
        """构建报告头部"""
        return f"""
    {self.analysis_config.display_separator}
    业务分析报告
    {self.analysis_config.display_separator}
    
    一、每日学习时长趋势图分析结论：
    {self.analysis_config.sub_separator}"""
    
    def _build_trend_analysis(
        self,
        daily_stats: pd.DataFrame,
        weekly_stats: pd.DataFrame,
        trend_metrics: Dict[str, Any]
    ) -> str:
        """
        构建趋势分析部分
        
        Args:
            daily_stats: 日维度统计数据
            weekly_stats: 周维度统计数据
            trend_metrics: 趋势指标
            
        Returns:
            str: 趋势分析文本
        """
        daily_stats_with_metrics = trend_metrics['daily_stats_with_metrics']
        
        if len(daily_stats) > self.analysis_config.trend_comparison_days:
            trend = (
                daily_stats_with_metrics['移动平均'].iloc[-1] - 
                daily_stats_with_metrics['移动平均'].iloc[-self.analysis_config.trend_comparison_days]
            )
        else:
            trend = 0
        
        recent_weekly_avg = weekly_stats['有效学习人次'].tail(4).mean()
        early_weekly_avg = weekly_stats['有效学习人次'].head(4).mean()
        
        weekend_learning = trend_metrics['weekend_learning']
        weekday_learning = trend_metrics['weekday_learning']
        
        trend_direction = '上升' if trend > 0 else '下降' if trend < 0 else '平稳'
        activity_level = '较高水平' if recent_weekly_avg > early_weekly_avg else '波动状态'
        weekend_comparison = '高于' if weekend_learning > weekday_learning else '低于'
        learning_preference = (
            '更倾向于利用空闲时间进行学习' 
            if weekend_learning > weekday_learning 
            else '主要在工作日进行系统性学习'
        )
        
        return f"""
    1. 总体趋势：
       - 最近一个月学习时长趋势：{trend_direction}
       - 7天移动平均显示：整体学习活跃度保持{activity_level}
    
    2. 学员学习行为规律：
       - 工作日日均学习时长：{weekday_learning:.0f}分钟
       - 周末日均学习时长：{weekend_learning:.0f}分钟
       - 周末学习活跃度：{weekend_comparison}工作日，
         说明学员{learning_preference}
    
    3. 平台运营特征：
       - 学习时长存在明显的周度波动规律
       - 峰值日期通常对应平台活动或新课程上线
       - 谷值日期通常出现在节假日前后
    """
    
    def _build_pie_analysis(self) -> str:
        """构建饼图分析部分"""
        return f"""
    {self.analysis_config.sub_separator}
    二、课程完成率饼图优缺点分析：
    {self.analysis_config.sub_separator}
    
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
    
    def _build_recommendations(
        self,
        weekly_stats: pd.DataFrame,
        df_clean: pd.DataFrame
    ) -> str:
        """
        构建优化建议部分
        
        Args:
            weekly_stats: 周维度统计数据
            df_clean: 清洗后的原始数据
            
        Returns:
            str: 优化建议文本
        """
        avg_weekly_duration = weekly_stats['平均学习时长(分钟)'].mean()
        completion_rate = df_clean['完成状态'].mean()
        
        return f"""
    {self.analysis_config.sub_separator}
    三、在线教育学习行为优化建议：
    {self.analysis_config.sub_separator}
    
    基于本次数据分析结果，提出以下优化建议：
    
    1. 学习时长优化：
       - 当前平均单次学习时长约为 {avg_weekly_duration:.1f} 分钟，建议设置45-60分钟的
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
    {self.analysis_config.display_separator}
    """


class ReportGenerator(LoggerMixin):
    """报告生成器类"""
    
    def __init__(self, analysis_config: Optional[AnalysisConfig] = None):
        """
        初始化报告生成器
        
        Args:
            analysis_config: 分析配置
        """
        self.analysis_config = analysis_config or AnalysisConfig()
        self.business_analyzer = BusinessAnalyzer(analysis_config)
    
    def generate_full_report(
        self,
        daily_stats: pd.DataFrame,
        weekly_stats: pd.DataFrame,
        df_clean: pd.DataFrame,
        output_file: Optional[str] = None
    ) -> str:
        """
        生成完整报告
        
        Args:
            daily_stats: 日维度统计数据
            weekly_stats: 周维度统计数据
            df_clean: 清洗后的原始数据
            output_file: 输出文件路径（可选）
            
        Returns:
            str: 完整报告文本
        """
        report = self.business_analyzer.analyze(
            daily_stats, 
            weekly_stats, 
            df_clean
        )
        
        if output_file:
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(report)
                self.logger.info(f"报告已保存至：{output_file}")
            except Exception as e:
                self.logger.error(f"保存报告失败: {e}")
        
        return report


def business_analysis(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame
) -> str:
    """
    业务分析的便捷函数
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的原始数据
        
    Returns:
        str: 业务分析报告
    """
    analyzer = BusinessAnalyzer()
    return analyzer.analyze(daily_stats, weekly_stats, df_clean)
