"""
数据层模块 - 提供数据生成和清洗功能

该模块包含：
- 数据生成器类
- 数据清洗器类
- 数据验证工具

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Tuple

from config import DataConfig, CleanConfig, AnalysisConfig
from logger import LoggerMixin, get_logger


class DataGenerator(LoggerMixin):
    """数据生成器类"""
    
    def __init__(
        self,
        data_config: Optional[DataConfig] = None,
        analysis_config: Optional[AnalysisConfig] = None
    ):
        """
        初始化数据生成器
        
        Args:
            data_config: 数据生成配置
            analysis_config: 分析配置
        """
        self.data_config = data_config or DataConfig()
        self.analysis_config = analysis_config or AnalysisConfig()
    
    def generate_sample_data(
        self,
        n_records: Optional[int] = None,
        n_students: Optional[int] = None,
        n_courses: Optional[int] = None,
        date_range_days: Optional[int] = None
    ) -> pd.DataFrame:
        """
        生成模拟的在线教育学习行为数据
        
        Args:
            n_records: 记录数量，默认使用配置值
            n_students: 学员数量，默认使用配置值
            n_courses: 课程数量，默认使用配置值
            date_range_days: 日期范围天数，默认使用配置值
            
        Returns:
            pd.DataFrame: 生成的数据框
            
        Raises:
            ValueError: 当参数不合法时抛出
            
        Example:
            >>> generator = DataGenerator()
            >>> df = generator.generate_sample_data(n_records=5000)
        """
        if n_records is None:
            n_records = self.data_config.n_records
        if n_students is None:
            n_students = self.data_config.n_students
        if n_courses is None:
            n_courses = self.data_config.n_courses
        if date_range_days is None:
            date_range_days = self.data_config.date_range_days
        
        if n_records <= 0:
            raise ValueError(f"记录数量必须大于0，当前值: {n_records}")
        if n_students <= 0:
            raise ValueError(f"学员数量必须大于0，当前值: {n_students}")
        if n_courses <= 0:
            raise ValueError(f"课程数量必须大于0，当前值: {n_courses}")
        
        np.random.seed(self.data_config.random_seed)
        random.seed(self.data_config.random_seed)
        
        student_ids = [
            f'{self.data_config.student_id_prefix}{i:04d}' 
            for i in range(1, n_students + 1)
        ]
        course_ids = [
            f'{self.data_config.course_id_prefix}{i:03d}' 
            for i in range(1, n_courses + 1)
        ]
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=date_range_days)
        date_range = [start_date + timedelta(days=x) for x in range(date_range_days)]
        
        normal_count = int(n_records * self.data_config.normal_duration_ratio)
        zero_count = int(n_records * self.data_config.zero_duration_ratio)
        abnormal_count = n_records - normal_count - zero_count
        
        durations = np.concatenate([
            np.random.randint(
                self.data_config.normal_duration_range[0],
                self.data_config.normal_duration_range[1] + 1,
                normal_count
            ),
            np.zeros(zero_count),
            np.random.randint(
                self.data_config.abnormal_duration_range[0],
                self.data_config.abnormal_duration_range[1] + 1,
                abnormal_count
            )
        ])
        
        data = {
            '学员ID': np.random.choice(student_ids, n_records),
            '课程ID': np.random.choice(course_ids, n_records),
            '学习时长': durations,
            '完成状态': np.random.choice(
                [0, 1], 
                n_records, 
                p=self.data_config.completion_weights
            ),
            '学习日期': np.random.choice(date_range, n_records)
        }
        
        df = pd.DataFrame(data)
        
        df = self._introduce_data_issues(df, n_records)
        
        self.logger.info(f"成功生成 {len(df)} 条模拟数据记录")
        return df
    
    def _introduce_data_issues(self, df: pd.DataFrame, n_records: int) -> pd.DataFrame:
        """
        引入数据问题（缺失值、重复记录）
        
        Args:
            df: 原始数据框
            n_records: 记录数量
            
        Returns:
            pd.DataFrame: 包含问题的数据框
        """
        missing_duration_count = min(
            self.data_config.missing_duration_count, 
            len(df) - 1
        )
        missing_student_count = min(
            self.data_config.missing_student_id_count, 
            len(df) - 1
        )
        duplicate_count = min(
            self.data_config.duplicate_count, 
            len(df) // 2
        )
        
        if missing_duration_count > 0:
            df.loc[np.random.choice(df.index, missing_duration_count, replace=False), '学习时长'] = np.nan
        if missing_student_count > 0:
            df.loc[np.random.choice(df.index, missing_student_count, replace=False), '学员ID'] = np.nan
        if duplicate_count > 0:
            df = pd.concat([df, df.sample(duplicate_count)], ignore_index=True)
        
        return df


class DataCleaner(LoggerMixin):
    """数据清洗器类"""
    
    def __init__(
        self,
        clean_config: Optional[CleanConfig] = None,
        analysis_config: Optional[AnalysisConfig] = None
    ):
        """
        初始化数据清洗器
        
        Args:
            clean_config: 数据清洗配置
            analysis_config: 分析配置
        """
        self.clean_config = clean_config or CleanConfig()
        self.analysis_config = analysis_config or AnalysisConfig()
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        清洗在线教育学习行为数据
        
        Args:
            df: 原始数据框
            
        Returns:
            pd.DataFrame: 清洗后的数据框
            
        Raises:
            ValueError: 当输入数据为空时抛出
            
        Example:
            >>> cleaner = DataCleaner()
            >>> df_clean = cleaner.clean_data(df)
        """
        if df is None or df.empty:
            raise ValueError("输入数据不能为空")
        
        self.logger.info(self.analysis_config.display_separator)
        self.logger.info("数据清洗开始...")
        self.logger.info(self.analysis_config.display_separator)
        
        original_count = len(df)
        self.logger.info(f"原始数据记录数：{original_count}")
        
        df_clean = df.copy()
        
        df_clean = self._remove_duplicates(df_clean, original_count)
        df_clean = self._handle_missing_values(df_clean)
        df_clean = self._filter_invalid_duration(df_clean)
        df_clean = self._process_dates(df_clean)
        df_clean = self._ensure_column_types(df_clean)
        
        self.logger.info(self.analysis_config.sub_separator)
        self.logger.info(f"清洗后有效数据记录数：{len(df_clean)}")
        self.logger.info(f"数据清洗完成，共移除：{original_count - len(df_clean)} 条无效记录")
        self.logger.info(f"数据保留率：{len(df_clean)/original_count:.2%}")
        self.logger.info(self.analysis_config.display_separator)
        
        return df_clean
    
    def _remove_duplicates(self, df: pd.DataFrame, original_count: int) -> pd.DataFrame:
        """
        移除重复记录
        
        Args:
            df: 数据框
            original_count: 原始记录数
            
        Returns:
            pd.DataFrame: 去重后的数据框
        """
        df_clean = df.drop_duplicates()
        removed_count = original_count - len(df_clean)
        self.logger.info(f"移除重复记录：{removed_count} 条")
        return df_clean
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理缺失值
        
        Args:
            df: 数据框
            
        Returns:
            pd.DataFrame: 处理缺失值后的数据框
        """
        missing_before = df.isnull().any(axis=1).sum()
        df_clean = df.dropna(subset=self.clean_config.required_columns)
        removed_count = missing_before - df_clean.isnull().any(axis=1).sum()
        self.logger.info(f"移除缺失值记录：{removed_count} 条")
        return df_clean
    
    def _filter_invalid_duration(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        过滤异常学习时长
        
        Args:
            df: 数据框
            
        Returns:
            pd.DataFrame: 过滤后的数据框
        """
        invalid_mask = (
            (df['学习时长'] <= self.clean_config.min_valid_duration) | 
            (df['学习时长'] > self.clean_config.max_valid_duration)
        )
        invalid_count = invalid_mask.sum()
        df_clean = df[~invalid_mask]
        self.logger.info(f"移除异常学习时长记录：{invalid_count} 条")
        return df_clean
    
    def _process_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理日期格式
        
        Args:
            df: 数据框
            
        Returns:
            pd.DataFrame: 处理日期后的数据框
        """
        df_clean = df.copy()
        df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'], errors='coerce')
        invalid_count = df_clean['学习日期'].isnull().sum()
        df_clean = df_clean.dropna(subset=['学习日期'])
        self.logger.info(f"移除无效日期记录：{invalid_count} 条")
        return df_clean
    
    def _ensure_column_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        确保列数据类型正确
        
        Args:
            df: 数据框
            
        Returns:
            pd.DataFrame: 类型转换后的数据框
        """
        df_clean = df.copy()
        df_clean['完成状态'] = df_clean['完成状态'].astype(int)
        return df_clean
    
    def validate_dataframe(
        self, 
        df: pd.DataFrame, 
        required_columns: Optional[list] = None
    ) -> Tuple[bool, str]:
        """
        验证数据框是否符合要求
        
        Args:
            df: 待验证的数据框
            required_columns: 必需的列名列表
            
        Returns:
            Tuple[bool, str]: (是否验证通过, 错误信息)
        """
        if df is None or df.empty:
            return False, "数据框为空"
        
        required_columns = required_columns or self.clean_config.required_columns
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            return False, f"缺少必需列: {missing_columns}"
        
        return True, "验证通过"


def generate_sample_data(n_records: int = 10000) -> pd.DataFrame:
    """
    生成模拟数据的便捷函数
    
    Args:
        n_records: 记录数量
        
    Returns:
        pd.DataFrame: 生成的数据框
    """
    generator = DataGenerator()
    config = DataConfig(n_records=n_records)
    generator.data_config = config
    return generator.generate_sample_data()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗数据的便捷函数
    
    Args:
        df: 原始数据框
        
    Returns:
        pd.DataFrame: 清洗后的数据框
    """
    cleaner = DataCleaner()
    return cleaner.clean_data(df)
