"""
配置模块单元测试

测试配置类的初始化和功能。
"""

import os
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    DataGenerationConfig,
    DataCleaningConfig,
    VisualizationConfig,
    AnalysisConfig,
    PathConfig,
    LoggingConfig,
    AppConfig
)


class TestDataGenerationConfig:
    """测试数据生成配置"""
    
    def test_default_values(self):
        """测试默认值"""
        cfg = DataGenerationConfig()
        assert cfg.n_records == 10000
        assert cfg.n_students == 500
        assert cfg.n_courses == 50
        assert cfg.random_seed == 42
    
    def test_custom_values(self):
        """测试自定义值"""
        cfg = DataGenerationConfig(n_records=100, n_students=10)
        assert cfg.n_records == 100
        assert cfg.n_students == 10


class TestDataCleaningConfig:
    """测试数据清洗配置"""
    
    def test_default_values(self):
        """测试默认值"""
        cfg = DataCleaningConfig()
        assert cfg.min_duration == 1
        assert cfg.max_duration == 1440
        assert '学员ID' in cfg.required_columns
        assert '学习时长' in cfg.required_columns


class TestVisualizationConfig:
    """测试可视化配置"""
    
    def test_default_values(self):
        """测试默认值"""
        cfg = VisualizationConfig()
        assert cfg.dpi == 300
        assert cfg.color_primary == '#2E86AB'
        assert cfg.figure_size_daily == (14, 7)


class TestPathConfig:
    """测试路径配置"""
    
    def test_default_paths(self):
        """测试默认路径"""
        cfg = PathConfig()
        assert cfg.output_dir == './output'
        assert cfg.daily_trend_filename == 'daily_trend.png'
    
    def test_path_properties(self):
        """测试路径属性"""
        cfg = PathConfig()
        assert 'daily_trend.png' in cfg.daily_trend_path
        assert 'completion_rate.png' in cfg.completion_rate_path


class TestAppConfig:
    """测试应用主配置"""
    
    def test_config_initialization(self):
        """测试配置初始化"""
        cfg = AppConfig()
        assert cfg.data is not None
        assert cfg.cleaning is not None
        assert cfg.viz is not None
        assert cfg.analysis is not None
        assert cfg.paths is not None
        assert cfg.logging is not None
    
    def test_to_dict(self):
        """测试转换为字典"""
        cfg = AppConfig()
        config_dict = cfg.to_dict()
        assert 'data' in config_dict
        assert 'cleaning' in config_dict
        assert 'visualization' in config_dict


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
