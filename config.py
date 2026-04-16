"""
配置模块 - 集中管理所有配置常量

该模块包含以下配置类：
- DataConfig: 数据生成相关配置
- CleanConfig: 数据清洗相关配置
- VisualConfig: 可视化相关配置
- PathConfig: 文件路径相关配置
- LogConfig: 日志相关配置

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    """数据生成配置类"""
    
    n_records: int = 10000
    n_students: int = 500
    n_courses: int = 50
    date_range_days: int = 180
    random_seed: int = 42
    
    student_id_prefix: str = "STU_"
    course_id_prefix: str = "COURSE_"
    
    normal_duration_range: Tuple[int, int] = (1, 120)
    normal_duration_ratio: float = 0.85
    zero_duration_ratio: float = 0.08
    abnormal_duration_range: Tuple[int, int] = (1441, 2880)
    abnormal_duration_ratio: float = 0.07
    
    completion_weights: Tuple[float, float] = (0.35, 0.65)
    
    missing_duration_count: int = 100
    missing_student_id_count: int = 50
    duplicate_count: int = 100


@dataclass
class CleanConfig:
    """数据清洗配置类"""
    
    max_valid_duration: int = 1440
    min_valid_duration: int = 1
    
    required_columns: List[str] = field(default_factory=lambda: [
        '学员ID', '课程ID', '学习时长', '学习日期', '完成状态'
    ])
    
    column_types: Dict[str, str] = field(default_factory=lambda: {
        '学员ID': 'str',
        '课程ID': 'str',
        '学习时长': 'float',
        '学习日期': 'datetime',
        '完成状态': 'int'
    })


@dataclass
class VisualConfig:
    """可视化配置类"""
    
    figure_size_daily_trend: Tuple[int, int] = (14, 7)
    figure_size_pie: Tuple[int, int] = (10, 10)
    
    line_color: str = '#2E86AB'
    line_width: int = 2
    marker_size: int = 4
    
    peak_color: str = '#F24236'
    valley_color: str = '#3F7D20'
    
    pie_colors: List[str] = field(default_factory=lambda: ['#FF6B6B', '#4ECDC4'])
    pie_labels: List[str] = field(default_factory=lambda: ['未完成', '已完成'])
    
    title_fontsize: int = 16
    label_fontsize: int = 12
    text_fontsize: int = 14
    
    grid_alpha: float = 0.7
    grid_linestyle: str = '--'
    
    dpi: int = 300
    
    font_sans_serif: List[str] = field(default_factory=lambda: [
        'SimHei', 'Microsoft YaHei', 'DejaVu Sans'
    ])
    axes_unicode_minus: bool = False


@dataclass
class PathConfig:
    """文件路径配置类"""
    
    daily_trend_filename: str = 'daily_trend.png'
    completion_rate_filename: str = 'completion_rate.png'
    log_filename: str = 'education_analysis.log'
    
    output_dir: str = './output'
    log_dir: str = './logs'


@dataclass
class LogConfig:
    """日志配置类"""
    
    log_level: str = 'INFO'
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    date_format: str = '%Y-%m-%d %H:%M:%S'
    
    console_output: bool = True
    file_output: bool = True


@dataclass
class AnalysisConfig:
    """分析配置类"""
    
    rolling_window: int = 7
    trend_comparison_days: int = 30
    weekend_days: Tuple[int, int] = (5, 6)
    
    display_separator: str = '=' * 60
    sub_separator: str = '-' * 60


class Config:
    """统一配置管理类"""
    
    def __init__(
        self,
        data_config: DataConfig = None,
        clean_config: CleanConfig = None,
        visual_config: VisualConfig = None,
        path_config: PathConfig = None,
        log_config: LogConfig = None,
        analysis_config: AnalysisConfig = None
    ):
        self.data = data_config or DataConfig()
        self.clean = clean_config or CleanConfig()
        self.visual = visual_config or VisualConfig()
        self.path = path_config or PathConfig()
        self.log = log_config or LogConfig()
        self.analysis = analysis_config or AnalysisConfig()
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'Config':
        """
        从字典创建配置对象
        
        Args:
            config_dict: 配置字典
            
        Returns:
            Config: 配置对象实例
        """
        return cls(
            data_config=DataConfig(**config_dict.get('data', {})),
            clean_config=CleanConfig(**config_dict.get('clean', {})),
            visual_config=VisualConfig(**config_dict.get('visual', {})),
            path_config=PathConfig(**config_dict.get('path', {})),
            log_config=LogConfig(**config_dict.get('log', {})),
            analysis_config=AnalysisConfig(**config_dict.get('analysis', {}))
        )


DEFAULT_CONFIG = Config()
