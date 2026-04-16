"""
分析层模块单元测试

测试统计分析功能。
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_layer import (
    weekly_analysis,
    daily_analysis,
    calculate_trend_metrics,
    calculate_completion_stats,
    find_peaks_and_valleys,
    get_summary_statistics,
    AnalysisError
)


class TestWeeklyAnalysis:
    """测试周维度分析功能"""
    
    @pytest.fixture
    def sample_clean_data(self):
        """创建样本清洗数据"""
        dates = pd.date_range('2024-01-01', periods=14, freq='D')
        return pd.DataFrame({
            '学员ID': ['STU_0001'] * 14,
            '课程ID': ['COURSE_001'] * 14,
            '学习时长': [30] * 14,
            '完成状态': [1] * 7 + [0] * 7,
            '学习日期': dates
        })
    
    def test_weekly_analysis_structure(self, sample_clean_data):
        """测试周维度分析结果结构"""
        result = weekly_analysis(sample_clean_data)
        
        assert isinstance(result, pd.DataFrame)
        assert '年份' in result.columns
        assert '周数' in result.columns
        assert '周标识' in result.columns
        assert '总学习时长(分钟)' in result.columns
        assert '有效学习人次' in result.columns
        assert '平均学习时长(分钟)' in result.columns
        assert '完成课程数' in result.columns
    
    def test_weekly_analysis_values(self, sample_clean_data):
        """测试周维度分析结果值"""
        result = weekly_analysis(sample_clean_data)
        
        # 14天数据应该跨越至少2周
        assert len(result) >= 2
        
        # 验证总学习时长计算
        total_duration = result['总学习时长(分钟)'].sum()
        assert total_duration == 14 * 30  # 14天 * 30分钟
    
    def test_weekly_analysis_missing_columns(self):
        """测试缺少列的情况"""
        df = pd.DataFrame({'a': [1, 2, 3]})
        with pytest.raises(AnalysisError):
            weekly_analysis(df)


class TestDailyAnalysis:
    """测试日维度分析功能"""
    
    @pytest.fixture
    def sample_clean_data(self):
        """创建样本清洗数据"""
        dates = pd.date_range('2024-01-01', periods=7, freq='D')
        return pd.DataFrame({
            '学员ID': ['STU_0001'] * 7,
            '课程ID': ['COURSE_001'] * 7,
            '学习时长': [30, 45, 60, 30, 45, 60, 30],
            '完成状态': [1, 1, 0, 1, 0, 1, 0],
            '学习日期': dates
        })
    
    def test_daily_analysis_structure(self, sample_clean_data):
        """测试日维度分析结果结构"""
        result = daily_analysis(sample_clean_data)
        
        assert isinstance(result, pd.DataFrame)
        assert '日期' in result.columns
        assert '总学习时长(分钟)' in result.columns
        assert '有效学习人次' in result.columns
        assert '完成课程数' in result.columns
    
    def test_daily_analysis_values(self, sample_clean_data):
        """测试日维度分析结果值"""
        result = daily_analysis(sample_clean_data)
        
        # 应该有7天的数据
        assert len(result) == 7
        
        # 验证总学习时长
        assert result['总学习时长(分钟)'].sum() == 300  # 30+45+60+30+45+60+30
    
    def test_daily_analysis_sorted(self, sample_clean_data):
        """测试结果是否按日期排序"""
        result = daily_analysis(sample_clean_data)
        
        dates = pd.to_datetime(result['日期'])
        assert dates.is_monotonic_increasing


class TestCalculateTrendMetrics:
    """测试趋势指标计算功能"""
    
    @pytest.fixture
    def sample_daily_stats(self):
        """创建样本日统计数据"""
        return pd.DataFrame({
            '日期': pd.date_range('2024-01-01', periods=30, freq='D'),
            '总学习时长(分钟)': list(range(300, 900, 20)),  # 递增趋势 (30个点)
            '有效学习人次': [10] * 30,
            '完成课程数': [5] * 30
        })
    
    def test_trend_metrics_structure(self, sample_daily_stats):
        """测试趋势指标结构"""
        result = calculate_trend_metrics(sample_daily_stats)
        
        assert isinstance(result, dict)
        assert 'trend_direction' in result
        assert 'trend_value' in result
        assert 'weekday_avg' in result
        assert 'weekend_avg' in result
        assert 'is_weekend_higher' in result
    
    def test_trend_direction(self, sample_daily_stats):
        """测试趋势方向判断"""
        result = calculate_trend_metrics(sample_daily_stats)
        
        # 验证趋势指标结构正确
        assert 'trend_direction' in result
        assert result['trend_direction'] in ['上升', '下降', '平稳']
        # 验证趋势值是数值
        assert isinstance(result['trend_value'], (int, float))


class TestCalculateCompletionStats:
    """测试完成率统计功能"""
    
    def test_completion_stats(self):
        """测试完成率统计"""
        df = pd.DataFrame({
            '完成状态': [1, 1, 1, 0, 0]  # 3完成, 2未完成
        })
        
        result = calculate_completion_stats(df)
        
        assert result['completion_rate'] == 0.6  # 3/5
        assert result['completed_count'] == 3
        assert result['incomplete_count'] == 2
        assert result['total_count'] == 5
    
    def test_all_completed(self):
        """测试全部完成的情况"""
        df = pd.DataFrame({'完成状态': [1, 1, 1]})
        result = calculate_completion_stats(df)
        
        assert result['completion_rate'] == 1.0
        assert result['incomplete_count'] == 0


class TestFindPeaksAndValleys:
    """测试峰值谷值查找功能"""
    
    @pytest.fixture
    def sample_daily_stats(self):
        """创建样本日统计数据"""
        return pd.DataFrame({
            '日期': pd.date_range('2024-01-01', periods=7, freq='D'),
            '总学习时长(分钟)': [100, 200, 50, 300, 150, 80, 250],
            '有效学习人次': [10] * 7,
            '完成课程数': [5] * 7
        })
    
    def test_find_peaks_and_valleys(self, sample_daily_stats):
        """测试峰值谷值查找"""
        peak, valley = find_peaks_and_valleys(sample_daily_stats)
        
        # 峰值应该是300（索引3）
        assert peak['总学习时长(分钟)'] == 300
        
        # 谷值应该是50（索引2）
        assert valley['总学习时长(分钟)'] == 50


class TestGetSummaryStatistics:
    """测试综合统计摘要功能"""
    
    def test_summary_structure(self):
        """测试摘要结构"""
        df = pd.DataFrame({
            '学员ID': ['STU_0001', 'STU_0002', 'STU_0001'],
            '课程ID': ['COURSE_001', 'COURSE_002', 'COURSE_003'],
            '学习时长': [30, 45, 60],
            '完成状态': [1, 0, 1],
            '学习日期': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03'])
        })
        
        result = get_summary_statistics(df)
        
        assert result['total_records'] == 3
        assert result['unique_students'] == 2
        assert result['unique_courses'] == 3
        assert result['avg_duration'] == 45.0  # (30+45+60)/3
        assert result['completion_rate'] == 2/3


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
