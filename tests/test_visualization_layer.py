"""
可视化层模块单元测试

测试图表生成功能。
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from visualization_layer import (
    setup_matplotlib,
    validate_save_path,
    save_figure,
    plot_daily_trend,
    plot_completion_rate,
    VisualizationError
)
from config import VisualizationConfig


class TestSetupMatplotlib:
    """测试Matplotlib配置功能"""
    
    def test_setup_matplotlib(self):
        """测试配置初始化"""
        setup_matplotlib()
        # 验证字体配置
        assert len(matplotlib.rcParams['font.sans-serif']) > 0


class TestValidateSavePath:
    """测试路径验证功能"""
    
    def test_valid_path(self, tmp_path):
        """测试有效路径"""
        path = tmp_path / "test.png"
        result = validate_save_path(path)
        assert isinstance(result, Path)
        assert result == path
    
    def test_create_directory(self, tmp_path):
        """测试自动创建目录"""
        path = tmp_path / "subdir" / "test.png"
        result = validate_save_path(path, create_dir=True)
        assert result.parent.exists()
    
    def test_invalid_extension(self, tmp_path):
        """测试不常见扩展名警告"""
        path = tmp_path / "test.xyz"
        # 不应该抛出异常，只是警告
        result = validate_save_path(path)
        assert result.suffix == '.xyz'


class TestSaveFigure:
    """测试图表保存功能"""
    
    def test_save_figure(self, tmp_path):
        """测试保存图表"""
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [1, 2, 3])
        
        save_path = tmp_path / "test_chart.png"
        result = save_figure(fig, save_path)
        
        assert result.exists()
        assert result.stat().st_size > 0
        
        plt.close(fig)
    
    def test_save_figure_creates_directory(self, tmp_path):
        """测试保存时创建目录"""
        fig, ax = plt.subplots()
        
        save_path = tmp_path / "new_dir" / "test_chart.png"
        result = save_figure(fig, save_path)
        
        assert result.exists()
        
        plt.close(fig)


class TestPlotDailyTrend:
    """测试每日趋势图功能"""
    
    @pytest.fixture
    def sample_daily_stats(self):
        """创建样本日统计数据"""
        return pd.DataFrame({
            '日期': pd.date_range('2024-01-01', periods=30, freq='D'),
            '总学习时长(分钟)': np.random.randint(200, 500, 30),
            '有效学习人次': np.random.randint(10, 30, 30),
            '完成课程数': np.random.randint(5, 15, 30)
        })
    
    def test_plot_daily_trend(self, sample_daily_stats, tmp_path):
        """测试绘制每日趋势图"""
        save_path = tmp_path / "daily_trend.png"
        
        fig = plot_daily_trend(sample_daily_stats, save_path=save_path)
        
        assert fig is not None
        assert save_path.exists()
        
        plt.close(fig)
    
    def test_plot_daily_trend_without_save(self, sample_daily_stats):
        """测试不保存的绘制"""
        fig = plot_daily_trend(sample_daily_stats, save_path=None)
        
        assert fig is not None
        
        plt.close(fig)
    
    def test_plot_daily_trend_missing_columns(self, tmp_path):
        """测试缺少列的情况"""
        df = pd.DataFrame({'a': [1, 2, 3]})
        
        with pytest.raises(VisualizationError):
            plot_daily_trend(df, save_path=tmp_path / "test.png")


class TestPlotCompletionRate:
    """测试完成率饼图功能"""
    
    @pytest.fixture
    def sample_clean_data(self):
        """创建样本清洗数据"""
        return pd.DataFrame({
            '学员ID': ['STU_0001'] * 100,
            '课程ID': ['COURSE_001'] * 100,
            '学习时长': [30] * 100,
            '完成状态': [1] * 60 + [0] * 40,  # 60%完成率
            '学习日期': pd.date_range('2024-01-01', periods=100, freq='h')
        })
    
    def test_plot_completion_rate(self, sample_clean_data, tmp_path):
        """测试绘制完成率饼图"""
        save_path = tmp_path / "completion_rate.png"
        
        fig = plot_completion_rate(sample_clean_data, save_path=save_path)
        
        assert fig is not None
        assert save_path.exists()
        
        plt.close(fig)
    
    def test_plot_completion_rate_missing_column(self, tmp_path):
        """测试缺少列的情况"""
        df = pd.DataFrame({'a': [1, 2, 3]})
        
        with pytest.raises(VisualizationError):
            plot_completion_rate(df, save_path=tmp_path / "test.png")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
