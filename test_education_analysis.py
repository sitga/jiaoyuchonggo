"""
单元测试模块 - 测试核心功能

该模块包含：
- 数据生成测试
- 数据清洗测试
- 周维度统计测试
- 日维度统计测试

运行测试:
    pytest test_education_analysis.py -v

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from config import DataConfig, CleanConfig, AnalysisConfig, Config
from data_layer import DataGenerator, DataCleaner
from analysis_layer import WeeklyAnalyzer, DailyAnalyzer


class TestDataGenerator:
    """数据生成器测试类"""
    
    def test_generate_sample_data_default(self):
        """测试默认参数生成数据"""
        generator = DataGenerator()
        df = generator.generate_sample_data(n_records=1000)
        
        assert df is not None
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1000
        
        required_columns = ['学员ID', '课程ID', '学习时长', '完成状态', '学习日期']
        for col in required_columns:
            assert col in df.columns
    
    def test_generate_sample_data_custom_params(self):
        """测试自定义参数生成数据"""
        generator = DataGenerator()
        df = generator.generate_sample_data(
            n_records=500,
            n_students=100,
            n_courses=20
        )
        
        assert len(df) >= 500
        
        unique_students = df['学员ID'].dropna().nunique()
        unique_courses = df['课程ID'].dropna().nunique()
        
        assert unique_students <= 100
        assert unique_courses <= 20
    
    def test_generate_sample_data_invalid_params(self):
        """测试非法参数抛出异常"""
        generator = DataGenerator()
        
        with pytest.raises(ValueError):
            generator.generate_sample_data(n_records=0)
        
        with pytest.raises(ValueError):
            generator.generate_sample_data(n_records=-100)
        
        with pytest.raises(ValueError):
            generator.generate_sample_data(n_students=0)
    
    def test_generate_sample_data_contains_issues(self):
        """测试生成的数据包含缺失值和重复记录"""
        generator = DataGenerator()
        df = generator.generate_sample_data(n_records=1000)
        
        has_missing = df.isnull().any().any()
        has_duplicates = df.duplicated().any()
        
        assert has_missing or has_duplicates


class TestDataCleaner:
    """数据清洗器测试类"""
    
    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        np.random.seed(42)
        n = 1000
        
        return pd.DataFrame({
            '学员ID': [f'STU_{i:04d}' for i in range(n)],
            '课程ID': [f'COURSE_{i % 50:03d}' for i in range(n)],
            '学习时长': np.concatenate([
                np.random.randint(1, 120, 800),
                np.zeros(100),
                np.random.randint(1441, 2880, 100)
            ]),
            '完成状态': np.random.choice([0, 1], n),
            '学习日期': [datetime.now() - timedelta(days=i % 180) for i in range(n)]
        })
    
    @pytest.fixture
    def dirty_data(self, sample_data):
        """创建包含问题的数据"""
        df = sample_data.copy()
        
        df.loc[0:10, '学习时长'] = np.nan
        df.loc[10:20, '学员ID'] = None
        
        df = pd.concat([df, df.head(50)], ignore_index=True)
        
        return df
    
    def test_clean_data_basic(self, sample_data):
        """测试基本数据清洗"""
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(sample_data)
        
        assert df_clean is not None
        assert isinstance(df_clean, pd.DataFrame)
        assert len(df_clean) > 0
        
        assert df_clean['学习时长'].isnull().sum() == 0
        assert df_clean['学员ID'].isnull().sum() == 0
        
        assert (df_clean['学习时长'] > 0).all()
        assert (df_clean['学习时长'] <= 1440).all()
    
    def test_clean_data_removes_duplicates(self, dirty_data):
        """测试移除重复记录"""
        cleaner = DataCleaner()
        original_count = len(dirty_data)
        df_clean = cleaner.clean_data(dirty_data)
        
        assert len(df_clean) < original_count
        assert not df_clean.duplicated().any()
    
    def test_clean_data_removes_missing_values(self, dirty_data):
        """测试移除缺失值"""
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(dirty_data)
        
        assert df_clean['学习时长'].isnull().sum() == 0
        assert df_clean['学员ID'].isnull().sum() == 0
    
    def test_clean_data_removes_invalid_duration(self, dirty_data):
        """测试移除异常学习时长"""
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(dirty_data)
        
        assert (df_clean['学习时长'] > 0).all()
        assert (df_clean['学习时长'] <= 1440).all()
    
    def test_clean_data_empty_input(self):
        """测试空数据输入"""
        cleaner = DataCleaner()
        
        with pytest.raises(ValueError):
            cleaner.clean_data(None)
        
        with pytest.raises(ValueError):
            cleaner.clean_data(pd.DataFrame())
    
    def test_validate_dataframe(self, sample_data):
        """测试数据验证"""
        cleaner = DataCleaner()
        
        is_valid, message = cleaner.validate_dataframe(sample_data)
        assert is_valid
        assert message == "验证通过"
        
        invalid_df = sample_data.drop(columns=['学员ID'])
        is_valid, message = cleaner.validate_dataframe(invalid_df)
        assert not is_valid
        assert "缺少必需列" in message


class TestWeeklyAnalyzer:
    """周维度分析器测试类"""
    
    @pytest.fixture
    def clean_data(self):
        """创建清洗后的测试数据"""
        np.random.seed(42)
        n = 1000
        
        dates = [datetime.now() - timedelta(days=i % 90) for i in range(n)]
        
        return pd.DataFrame({
            '学员ID': [f'STU_{i % 100:04d}' for i in range(n)],
            '课程ID': [f'COURSE_{i % 20:03d}' for i in range(n)],
            '学习时长': np.random.randint(10, 120, n),
            '完成状态': np.random.choice([0, 1], n),
            '学习日期': pd.to_datetime(dates)
        })
    
    def test_weekly_analysis_basic(self, clean_data):
        """测试基本周维度统计"""
        analyzer = WeeklyAnalyzer()
        weekly_stats = analyzer.analyze(clean_data)
        
        assert weekly_stats is not None
        assert isinstance(weekly_stats, pd.DataFrame)
        
        expected_columns = [
            '年份', '周数', '周标识', 
            '总学习时长(分钟)', '有效学习人次', 
            '平均学习时长(分钟)', '完成课程数'
        ]
        for col in expected_columns:
            assert col in weekly_stats.columns
    
    def test_weekly_analysis_aggregation(self, clean_data):
        """测试周维度聚合计算"""
        analyzer = WeeklyAnalyzer()
        weekly_stats = analyzer.analyze(clean_data)
        
        assert len(weekly_stats) > 0
        
        assert (weekly_stats['总学习时长(分钟)'] > 0).all()
        assert (weekly_stats['有效学习人次'] > 0).all()
        assert (weekly_stats['平均学习时长(分钟)'] > 0).all()
    
    def test_weekly_analysis_sorted(self, clean_data):
        """测试周维度统计排序"""
        analyzer = WeeklyAnalyzer()
        weekly_stats = analyzer.analyze(clean_data)
        
        years = weekly_stats['年份'].values
        weeks = weekly_stats['周数'].values
        
        for i in range(len(years) - 1):
            if years[i] == years[i + 1]:
                assert weeks[i] <= weeks[i + 1]
            else:
                assert years[i] < years[i + 1]
    
    def test_weekly_analysis_missing_columns(self):
        """测试缺少必需列"""
        analyzer = WeeklyAnalyzer()
        
        df_invalid = pd.DataFrame({
            '学员ID': ['STU_0001'],
            '学习时长': [60]
        })
        
        with pytest.raises(ValueError):
            analyzer.analyze(df_invalid)


class TestDailyAnalyzer:
    """日维度分析器测试类"""
    
    @pytest.fixture
    def clean_data(self):
        """创建清洗后的测试数据"""
        np.random.seed(42)
        n = 1000
        
        dates = [datetime.now() - timedelta(days=i % 60) for i in range(n)]
        
        return pd.DataFrame({
            '学员ID': [f'STU_{i % 100:04d}' for i in range(n)],
            '课程ID': [f'COURSE_{i % 20:03d}' for i in range(n)],
            '学习时长': np.random.randint(10, 120, n),
            '完成状态': np.random.choice([0, 1], n),
            '学习日期': pd.to_datetime(dates)
        })
    
    def test_daily_analysis_basic(self, clean_data):
        """测试基本日维度统计"""
        analyzer = DailyAnalyzer()
        daily_stats = analyzer.analyze(clean_data)
        
        assert daily_stats is not None
        assert isinstance(daily_stats, pd.DataFrame)
        
        expected_columns = [
            '日期', '总学习时长(分钟)', 
            '有效学习人次', '完成课程数'
        ]
        for col in expected_columns:
            assert col in daily_stats.columns
    
    def test_daily_analysis_aggregation(self, clean_data):
        """测试日维度聚合计算"""
        analyzer = DailyAnalyzer()
        daily_stats = analyzer.analyze(clean_data)
        
        assert len(daily_stats) > 0
        
        assert (daily_stats['总学习时长(分钟)'] > 0).all()
        assert (daily_stats['有效学习人次'] > 0).all()
    
    def test_daily_analysis_sorted(self, clean_data):
        """测试日维度统计排序"""
        analyzer = DailyAnalyzer()
        daily_stats = analyzer.analyze(clean_data)
        
        dates = daily_stats['日期'].values
        
        for i in range(len(dates) - 1):
            assert dates[i] <= dates[i + 1]
    
    def test_calculate_trend_metrics(self, clean_data):
        """测试趋势指标计算"""
        analyzer = DailyAnalyzer()
        daily_stats = analyzer.analyze(clean_data)
        
        metrics = analyzer.calculate_trend_metrics(daily_stats)
        
        assert 'weekend_learning' in metrics
        assert 'weekday_learning' in metrics
        assert 'peak_date' in metrics
        assert 'peak_value' in metrics
        assert 'valley_date' in metrics
        assert 'valley_value' in metrics
        
        assert metrics['peak_value'] >= metrics['valley_value']


class TestConfig:
    """配置测试类"""
    
    def test_default_config(self):
        """测试默认配置"""
        config = Config()
        
        assert config.data.n_records == 10000
        assert config.clean.max_valid_duration == 1440
        assert config.visual.dpi == 300
    
    def test_config_from_dict(self):
        """测试从字典创建配置"""
        config_dict = {
            'data': {'n_records': 5000},
            'clean': {'max_valid_duration': 1200}
        }
        
        config = Config.from_dict(config_dict)
        
        assert config.data.n_records == 5000
        assert config.clean.max_valid_duration == 1200
    
    def test_data_config_custom(self):
        """测试自定义数据配置"""
        config = DataConfig(
            n_records=2000,
            n_students=200,
            n_courses=30
        )
        
        assert config.n_records == 2000
        assert config.n_students == 200
        assert config.n_courses == 30


class TestIntegration:
    """集成测试类"""
    
    def test_full_pipeline(self):
        """测试完整分析流程"""
        generator = DataGenerator()
        df = generator.generate_sample_data(n_records=500)
        
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(df)
        
        weekly_analyzer = WeeklyAnalyzer()
        weekly_stats = weekly_analyzer.analyze(df_clean)
        
        daily_analyzer = DailyAnalyzer()
        daily_stats = daily_analyzer.analyze(df_clean)
        
        assert len(df_clean) > 0
        assert len(weekly_stats) > 0
        assert len(daily_stats) > 0
        
        assert df_clean['学习时长'].isnull().sum() == 0
        assert (df_clean['学习时长'] > 0).all()
        assert (df_clean['学习时长'] <= 1440).all()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
