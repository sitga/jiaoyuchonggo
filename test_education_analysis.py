# -*- coding: utf-8 -*-
"""单元测试用例

覆盖核心函数的单元测试：数据生成、数据清洗、周/日维度统计等。
使用pytest框架执行测试。

执行方式:
    pytest test_education_analysis.py -v
    pytest test_education_analysis.py -v --cov=education_analysis
"""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta

from education_analysis import (
    generate_sample_data,
    clean_data,
    weekly_analysis,
    daily_analysis,
    validate_dataframe,
    AnalysisConfig,
)


class TestDataValidation:
    """数据验证工具函数测试"""

    def test_validate_dataframe_empty(self):
        """测试空DataFrame验证"""
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="数据为空"):
            validate_dataframe(empty_df, ["学员ID"], "测试")

    def test_validate_dataframe_missing_columns(self):
        """测试缺少必需列的验证"""
        df = pd.DataFrame({"学员ID": [1, 2], "错误列": [3, 4]})
        with pytest.raises(ValueError, match="缺少必需列"):
            validate_dataframe(df, ["学员ID", "学习时长"], "测试")

    def test_validate_dataframe_success(self):
        """测试成功的DataFrame验证"""
        df = pd.DataFrame({"学员ID": [1, 2], "学习时长": [30, 60]})
        result = validate_dataframe(df, ["学员ID", "学习时长"], "测试")
        assert result is True


class TestDataGeneration:
    """数据生成函数测试"""

    def test_generate_sample_data_default(self):
        """测试默认参数生成数据"""
        df = generate_sample_data(n_records=1000)
        assert len(df) > 1000
        assert all(col in df.columns for col in ["学员ID", "课程ID", "学习时长", "完成状态", "学习日期"])

    def test_generate_sample_data_custom_size(self):
        """测试自定义数据量"""
        df = generate_sample_data(n_records=500, student_count=50, course_count=10)
        assert df["学员ID"].nunique() <= 50
        assert df["课程ID"].nunique() <= 10

    def test_generate_sample_data_contains_anomalies(self):
        """测试生成数据包含异常值"""
        df = generate_sample_data(n_records=5000)
        has_nan = df["学习时长"].isnull().any() or df["学员ID"].isnull().any()
        has_zero = (df["学习时长"] == 0).any()
        has_extreme = (df["学习时长"] > 1440).any()
        assert has_nan, "应该包含缺失值"
        assert has_zero, "应该包含0学习时长"
        assert has_extreme, "应该包含超过24小时的极端值"


class TestDataCleaning:
    """数据清洗函数测试"""

    @pytest.fixture
    def sample_raw_data(self):
        """生成测试用原始数据"""
        return generate_sample_data(n_records=2000)

    def test_clean_data_removes_duplicates(self):
        """测试去重功能"""
        base_date = datetime(2024, 1, 1)
        df = pd.DataFrame({
            "学员ID": ["STU_0001", "STU_0001", "STU_0002"],
            "课程ID": ["COURSE_001", "COURSE_001", "COURSE_002"],
            "学习时长": [30, 30, 60],
            "完成状态": [1, 1, 0],
            "学习日期": [base_date, base_date, base_date],
        })
        cleaned = clean_data(df)
        assert len(cleaned) == 2

    def test_clean_data_removes_missing_values(self):
        """测试缺失值处理"""
        df = pd.DataFrame({
            "学员ID": ["STU_0001", np.nan, "STU_0002"],
            "课程ID": ["COURSE_001", "COURSE_002", "COURSE_003"],
            "学习时长": [30, 45, np.nan],
            "完成状态": [1, 0, 1],
            "学习日期": [datetime.now(), datetime.now(), datetime.now()],
        })
        cleaned = clean_data(df)
        assert len(cleaned) == 1
        assert cleaned.iloc[0]["学员ID"] == "STU_0001"

    def test_clean_data_filters_duration(self):
        """测试学习时长异常值过滤"""
        df = pd.DataFrame({
            "学员ID": [f"STU_{i:04d}" for i in range(1, 6)],
            "课程ID": [f"COURSE_{i:03d}" for i in range(1, 6)],
            "学习时长": [-5, 0, 30, 1500, 2880],
            "完成状态": [1, 1, 1, 1, 1],
            "学习日期": [datetime.now()] * 5,
        })
        cleaned = clean_data(df)
        assert len(cleaned) == 1
        assert cleaned.iloc[0]["学习时长"] == 30

    def test_clean_data_custom_thresholds(self):
        """测试自定义阈值"""
        df = pd.DataFrame({
            "学员ID": ["STU_0001", "STU_0002", "STU_0003"],
            "课程ID": ["COURSE_001", "COURSE_002", "COURSE_003"],
            "学习时长": [10, 100, 500],
            "完成状态": [1, 1, 1],
            "学习日期": [datetime.now()] * 3,
        })
        cleaned = clean_data(df, min_duration=50, max_duration=200)
        assert len(cleaned) == 1
        assert cleaned.iloc[0]["学习时长"] == 100

    def test_clean_data_retention_rate(self):
        """测试数据保留率合理性"""
        raw_df = generate_sample_data(n_records=5000)
        cleaned_df = clean_data(raw_df)
        retention_rate = len(cleaned_df) / len(raw_df)
        assert 0.5 < retention_rate < 0.95


class TestWeeklyAnalysis:
    """周维度分析测试"""

    @pytest.fixture
    def cleaned_data(self):
        """生成清洗后的测试数据"""
        df = generate_sample_data(n_records=2000)
        return clean_data(df)

    def test_weekly_analysis_columns(self):
        """测试周统计结果列正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        weekly_stats = weekly_analysis(cleaned)

        expected_columns = [
            "年份", "周数", "周标识",
            "总学习时长(分钟)", "有效学习人次",
            "平均学习时长(分钟)", "完成课程数"
        ]
        assert all(col in weekly_stats.columns for col in expected_columns)

    def test_weekly_analysis_sorted(self):
        """测试周统计结果排序正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        weekly_stats = weekly_analysis(cleaned)

        years = weekly_stats["年份"].values
        weeks = weekly_stats["周数"].values
        for i in range(1, len(weekly_stats)):
            if years[i] == years[i - 1]:
                assert weeks[i] >= weeks[i - 1]

    def test_weekly_analysis_aggregations(self):
        """测试周统计聚合计算正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        weekly_stats = weekly_analysis(cleaned)

        assert weekly_stats["总学习时长(分钟)"].sum() > 0
        assert weekly_stats["有效学习人次"].sum() == len(cleaned)


class TestDailyAnalysis:
    """日维度分析测试"""

    @pytest.fixture
    def cleaned_data(self):
        """生成清洗后的测试数据"""
        df = generate_sample_data(n_records=2000)
        return clean_data(df)

    def test_daily_analysis_columns(self):
        """测试日统计结果列正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        daily_stats = daily_analysis(cleaned)

        expected_columns = ["日期", "总学习时长(分钟)", "有效学习人次", "完成课程数"]
        assert all(col in daily_stats.columns for col in expected_columns)

    def test_daily_analysis_sorted(self):
        """测试日统计结果排序正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        daily_stats = daily_analysis(cleaned)

        dates = daily_stats["日期"].values
        for i in range(1, len(daily_stats)):
            assert dates[i] >= dates[i - 1]

    def test_daily_analysis_aggregations(self):
        """测试日统计聚合计算正确性"""
        cleaned = clean_data(generate_sample_data(n_records=1000))
        daily_stats = daily_analysis(cleaned)

        assert daily_stats["总学习时长(分钟)"].sum() > 0
        assert daily_stats["有效学习人次"].sum() == len(cleaned)


class TestConfig:
    """配置类测试"""

    def test_config_constants(self):
        """测试配置常量完整性"""
        assert AnalysisConfig.RANDOM_SEED == 42
        assert AnalysisConfig.CLEANING_THRESHOLDS["max_duration"] == 1440
        assert AnalysisConfig.DATA_CONFIG["default_records"] == 10000

    def test_visualization_config(self):
        """测试可视化配置完整性"""
        assert "figure_size_large" in AnalysisConfig.VISUALIZATION_STYLES
        assert "colors" in AnalysisConfig.VISUALIZATION_STYLES
        assert "dpi" in AnalysisConfig.VISUALIZATION_STYLES


class TestPipelineIntegration:
    """完整流水线集成测试"""

    def test_full_data_pipeline(self):
        """测试完整数据处理流水线"""
        from education_analysis import run_data_pipeline

        df_clean, weekly_stats, daily_stats = run_data_pipeline(n_records=500)

        assert isinstance(df_clean, pd.DataFrame)
        assert isinstance(weekly_stats, pd.DataFrame)
        assert isinstance(daily_stats, pd.DataFrame)
        assert len(df_clean) > 0
        assert len(weekly_stats) > 0
        assert len(daily_stats) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
