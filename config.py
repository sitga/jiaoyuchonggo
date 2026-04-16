"""
在线教育学习行为数据分析系统 - 配置模块

本模块集中管理所有配置项，包括数据生成参数、清洗规则、
可视化样式、日志配置等，便于统一维护和修改。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path


@dataclass(frozen=True)
class DataGenerationConfig:
    """数据生成配置类
    
    定义模拟数据生成的各项参数，包括学员数、课程数、记录数等。
    
    Attributes:
        n_records: 总记录数，默认10000
        n_students: 学员数量，默认500
        n_courses: 课程数量，默认50
        date_range_days: 日期范围（天），默认180天（6个月）
        random_seed: 随机种子，用于结果可复现，默认42
        normal_duration_range: 正常学习时长范围（分钟），默认(1, 120)
        abnormal_duration_range: 异常学习时长范围（分钟），默认(1441, 2880)
        normal_data_ratio: 正常数据比例，默认0.85
        zero_duration_ratio: 零时长异常数据比例，默认0.08
        abnormal_duration_ratio: 超长时长异常数据比例，默认0.07
        completion_prob: 完成状态概率分布，默认[0.35, 0.65]
        missing_value_count: 缺失值数量（学习时长），默认100
        missing_student_count: 缺失学员ID数量，默认50
        duplicate_count: 重复记录数量，默认100
    """
    n_records: int = 10000
    n_students: int = 500
    n_courses: int = 50
    date_range_days: int = 180
    random_seed: int = 42
    
    # 学习时长分布
    normal_duration_range: tuple = (1, 120)
    abnormal_duration_range: tuple = (1441, 2880)
    
    # 数据比例
    normal_data_ratio: float = 0.85
    zero_duration_ratio: float = 0.08
    abnormal_duration_ratio: float = 0.07
    
    # 完成状态概率 [未完成, 已完成]
    completion_prob: List[float] = field(default_factory=lambda: [0.35, 0.65])
    
    # 异常数据注入
    missing_value_count: int = 100
    missing_student_count: int = 50
    duplicate_count: int = 100


@dataclass(frozen=True)
class DataCleaningConfig:
    """数据清洗配置类
    
    定义数据清洗的各项规则和阈值。
    
    Attributes:
        required_columns: 必填列列表
        min_duration: 最小有效学习时长（分钟），默认1
        max_duration: 最大有效学习时长（分钟），默认1440（24小时）
        date_format: 日期格式，默认自动识别
    """
    required_columns: List[str] = field(
        default_factory=lambda: ['学员ID', '课程ID', '学习时长', '学习日期', '完成状态']
    )
    min_duration: int = 1
    max_duration: int = 1440
    date_format: Optional[str] = None


@dataclass(frozen=True)
class VisualizationConfig:
    """可视化配置类
    
    定义图表样式、颜色、尺寸等可视化参数。
    
    Attributes:
        figure_size_daily: 每日趋势图尺寸，默认(14, 7)
        figure_size_pie: 饼图尺寸，默认(10, 10)
        dpi: 图片分辨率，默认300
        font_family: 字体列表，默认['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        color_primary: 主色调，默认'#2E86AB'
        color_peak: 峰值标记颜色，默认'#F24236'
        color_valley: 谷值标记颜色，默认'#3F7D20'
        color_incomplete: 未完成状态颜色，默认'#FF6B6B'
        color_complete: 已完成状态颜色，默认'#4ECDC4'
        line_width: 折线宽度，默认2
        marker_size: 标记点大小，默认4
        grid_alpha: 网格透明度，默认0.7
        bbox_alpha: 标注框透明度，默认0.8
    """
    figure_size_daily: tuple = (14, 7)
    figure_size_pie: tuple = (10, 10)
    dpi: int = 300
    font_family: List[str] = field(
        default_factory=lambda: ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    )
    
    # 颜色配置
    color_primary: str = '#2E86AB'
    color_peak: str = '#F24236'
    color_valley: str = '#3F7D20'
    color_incomplete: str = '#FF6B6B'
    color_complete: str = '#4ECDC4'
    
    # 样式配置
    line_width: float = 2.0
    marker_size: float = 4.0
    grid_alpha: float = 0.7
    bbox_alpha: float = 0.8


@dataclass(frozen=True)
class AnalysisConfig:
    """业务分析配置类
    
    定义业务分析的各项参数。
    
    Attributes:
        rolling_window: 移动平均窗口大小（天），默认7
        trend_compare_days: 趋势对比天数，默认30
        optimal_duration_min: 建议学习时长下限（分钟），默认45
        optimal_duration_max: 建议学习时长上限（分钟），默认60
    """
    rolling_window: int = 7
    trend_compare_days: int = 30
    optimal_duration_min: int = 45
    optimal_duration_max: int = 60


@dataclass
class PathConfig:
    """路径配置类
    
    定义文件保存路径，支持从环境变量读取。
    
    Attributes:
        output_dir: 输出目录，默认'./output'
        daily_trend_filename: 每日趋势图文件名
        completion_rate_filename: 完成率饼图文件名
        log_dir: 日志目录
    """
    output_dir: str = './output'
    daily_trend_filename: str = 'daily_trend.png'
    completion_rate_filename: str = 'completion_rate.png'
    log_dir: str = './logs'
    
    def __post_init__(self):
        """初始化后自动创建目录"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
    
    @property
    def daily_trend_path(self) -> str:
        """获取每日趋势图完整路径"""
        return os.path.join(self.output_dir, self.daily_trend_filename)
    
    @property
    def completion_rate_path(self) -> str:
        """获取完成率饼图完整路径"""
        return os.path.join(self.output_dir, self.completion_rate_filename)


@dataclass(frozen=True)
class LoggingConfig:
    """日志配置类
    
    定义日志输出格式、级别等参数。
    
    Attributes:
        level: 日志级别，默认'INFO'
        format: 日志格式字符串
        date_format: 日期格式字符串
        file_enabled: 是否启用文件日志，默认True
        console_enabled: 是否启用控制台日志，默认True
        max_bytes: 单个日志文件最大字节数，默认10MB
        backup_count: 备份文件数量，默认5
    """
    level: str = 'INFO'
    format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format: str = '%Y-%m-%d %H:%M:%S'
    file_enabled: bool = True
    console_enabled: bool = True
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


class AppConfig:
    """应用主配置类
    
    整合所有子配置，提供统一的配置访问入口。
    支持从环境变量覆盖默认配置。
    
    Example:
        >>> config = AppConfig()
        >>> print(config.data.n_records)
        >>> print(config.paths.output_dir)
    """
    
    def __init__(self):
        """初始化配置，支持环境变量覆盖"""
        self.data = DataGenerationConfig()
        self.cleaning = DataCleaningConfig()
        self.viz = VisualizationConfig()
        self.analysis = AnalysisConfig()
        self.paths = PathConfig()
        self.logging = LoggingConfig()
        
        # 从环境变量读取覆盖值
        self._load_from_env()
    
    def _load_from_env(self) -> None:
        """从环境变量加载配置覆盖值"""
        # 路径配置
        if os.getenv('OUTPUT_DIR'):
            self.paths.output_dir = os.getenv('OUTPUT_DIR')
            Path(self.paths.output_dir).mkdir(parents=True, exist_ok=True)
        
        if os.getenv('LOG_DIR'):
            self.paths.log_dir = os.getenv('LOG_DIR')
            Path(self.paths.log_dir).mkdir(parents=True, exist_ok=True)
        
        # 日志级别
        if os.getenv('LOG_LEVEL'):
            # 使用 object.__setattr__ 因为 dataclass 是 frozen
            object.__setattr__(self.logging, 'level', os.getenv('LOG_LEVEL'))
        
        # 数据生成配置
        if os.getenv('RANDOM_SEED'):
            object.__setattr__(self.data, 'random_seed', int(os.getenv('RANDOM_SEED')))
        
        if os.getenv('N_RECORDS'):
            object.__setattr__(self.data, 'n_records', int(os.getenv('N_RECORDS')))
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典格式
        
        Returns:
            包含所有配置项的字典
        """
        return {
            'data': self.data.__dict__,
            'cleaning': self.cleaning.__dict__,
            'visualization': self.viz.__dict__,
            'analysis': self.analysis.__dict__,
            'paths': {
                'output_dir': self.paths.output_dir,
                'daily_trend_path': self.paths.daily_trend_path,
                'completion_rate_path': self.paths.completion_rate_path,
                'log_dir': self.paths.log_dir,
            },
            'logging': self.logging.__dict__,
        }


# 全局配置实例
config = AppConfig()
