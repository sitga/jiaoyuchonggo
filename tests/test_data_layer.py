"""
数据层模块单元测试

测试数据生成、清洗和加载功能。
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_layer import (
    generate_sample_data,
    clean_data,
    validate_dataframe,
    get_cleaning_summary,
    DataGenerationError,
    DataCleaningError
)
from config import DataGenerationConfig, DataCleaningConfig


class TestGenerateSampleData:
    """测试数据生成功能"""
    
    def test_generate_basic(self):
        """测试基本数据生成"""
        df = generate_sample_data(n_records=100, n_students=10, n_courses=5)
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 100  # 包含重复数据
        assert '学员ID' in df.columns
        assert '课程ID' in df.columns
        assert '学习时长' in df.columns
        assert '完成状态' in df.columns
        assert '学习日期' in df.columns
    
    def test_generate_with_config(self):
        """测试使用配置生成数据"""
        cfg = DataGenerationConfig(n_records=500, n_students=50, n_courses=10)
        df = generate_sample_data(cfg=cfg)
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 500
    
    def test_random_seed_reproducibility(self):
        """测试随机种子可复现性"""
        df1 = generate_sample_data(n_records=1000, random_seed=42)
        df2 = generate_sample_data(n_records=1000, random_seed=42)
        # 验证基本统计信息相同
        assert df1['学习时长'].sum() == df2['学习时长'].sum()
        assert df1['完成状态'].sum() == df2['完成状态'].sum()
        assert len(df1) == len(df2)
    
    def test_data_types(self):
        """测试数据类型"""
        df = generate_sample_data(n_records=500)
        assert df['完成状态'].dtype in [np.int64, np.int32]
        assert pd.api.types.is_datetime64_any_dtype(df['学习日期'])


class TestValidateDataFrame:
    """测试数据验证功能"""
    
    def test_valid_dataframe(self):
        """测试有效DataFrame"""
        df = pd.DataFrame({
            '学员ID': ['STU_0001'],
            '课程ID': ['COURSE_001'],
            '学习时长': [30],
            '完成状态': [1],
            '学习日期': pd.to_datetime(['2024-01-01'])
        })
        assert validate_dataframe(df) is True
    
    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame()
        assert validate_dataframe(df) is False
    
    def test_none_input(self):
        """测试None输入"""
        assert validate_dataframe(None) is False
    
    def test_missing_columns(self):
        """测试缺少列"""
        df = pd.DataFrame({'a': [1, 2, 3]})
        assert validate_dataframe(df, required_columns=['a', 'b']) is False


class TestCleanData:
    """测试数据清洗功能"""
    
    @pytest.fixture
    def sample_dirty_data(self):
        """创建包含各种脏数据的样本"""
        return pd.DataFrame({
            '学员ID': ['STU_0001', 'STU_0002', None, 'STU_0001', 'STU_0003'],
            '课程ID': ['COURSE_001', 'COURSE_002', 'COURSE_003', 'COURSE_001', 'COURSE_004'],
            '学习时长': [30, 0, 60, 30, 1500],  # 包含0和超过1440的异常值
            '完成状态': [1, 0, 1, 1, 0],
            '学习日期': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03', 
                                      '2024-01-01', '2024-01-04'])
        })
    
    def test_clean_removes_duplicates(self, sample_dirty_data):
        """测试去除重复数据"""
        result = clean_data(sample_dirty_data)
        # 原始有5条，其中1条是重复的(STU_0001, COURSE_001)
        assert len(result) <= 4
    
    def test_clean_removes_missing_values(self, sample_dirty_data):
        """测试去除缺失值"""
        result = clean_data(sample_dirty_data)
        assert result['学员ID'].isnull().sum() == 0
    
    def test_clean_removes_invalid_duration(self, sample_dirty_data):
        """测试去除异常学习时长"""
        result = clean_data(sample_dirty_data)
        assert (result['学习时长'] > 0).all()
        assert (result['学习时长'] <= 1440).all()
    
    def test_clean_preserves_valid_data(self, sample_dirty_data):
        """测试保留有效数据"""
        result = clean_data(sample_dirty_data)
        # 至少应该保留STU_0002和STU_0003的有效记录
        assert len(result) >= 1
    
    def test_clean_with_config(self, sample_dirty_data):
        """测试使用配置清洗"""
        cfg = DataCleaningConfig(min_duration=5, max_duration=100)
        result = clean_data(sample_dirty_data, cfg=cfg)
        assert (result['学习时长'] >= 5).all()
        assert (result['学习时长'] <= 100).all()
    
    def test_clean_invalid_input(self):
        """测试无效输入"""
        with pytest.raises(DataCleaningError):
            clean_data(None)
        
        with pytest.raises(DataCleaningError):
            clean_data(pd.DataFrame())


class TestGetCleaningSummary:
    """测试清洗摘要功能"""
    
    def test_summary_structure(self):
        """测试摘要结构"""
        df_raw = pd.DataFrame({
            '学员ID': ['STU_0001', 'STU_0001', 'STU_0002'],
            '课程ID': ['COURSE_001', 'COURSE_001', 'COURSE_002'],
            '学习时长': [30, 30, 60],
            '完成状态': [1, 1, 0],
            '学习日期': pd.to_datetime(['2024-01-01', '2024-01-01', '2024-01-02'])
        })
        df_clean = clean_data(df_raw)
        
        summary = get_cleaning_summary(df_raw, df_clean)
        
        assert 'original_count' in summary
        assert 'final_count' in summary
        assert 'removed_count' in summary
        assert 'retention_rate' in summary
        assert summary['original_count'] == 3
        assert summary['final_count'] == 2  # 去除重复后


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
