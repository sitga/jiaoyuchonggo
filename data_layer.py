"""
在线教育学习行为数据分析系统 - 数据层模块

本模块负责数据的生成、加载、清洗和验证，提供标准化的数据接口。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union

import numpy as np
import pandas as pd

from config import config, DataGenerationConfig, DataCleaningConfig

logger = logging.getLogger(__name__)


class DataGenerationError(Exception):
    """数据生成异常"""
    pass


class DataCleaningError(Exception):
    """数据清洗异常"""
    pass


class DataLoaderError(Exception):
    """数据加载异常"""
    pass


def generate_sample_data(
    n_records: Optional[int] = None,
    n_students: Optional[int] = None,
    n_courses: Optional[int] = None,
    date_range_days: Optional[int] = None,
    random_seed: Optional[int] = None,
    cfg: Optional[DataGenerationConfig] = None
) -> pd.DataFrame:
    """生成模拟的在线教育学习行为数据
    
    根据配置参数生成包含学员ID、课程ID、学习时长、完成状态、
    学习日期等字段的模拟数据，并注入一定比例的异常数据用于测试清洗逻辑。
    
    Args:
        n_records: 总记录数，默认使用配置值
        n_students: 学员数量，默认使用配置值
        n_courses: 课程数量，默认使用配置值
        date_range_days: 日期范围（天），默认使用配置值
        random_seed: 随机种子，默认使用配置值
        cfg: 数据生成配置对象，如提供则优先使用
    
    Returns:
        包含模拟学习行为数据的DataFrame
    
    Raises:
        DataGenerationError: 数据生成过程中发生错误
    
    Example:
        >>> df = generate_sample_data(n_records=1000, n_students=50)
        >>> print(df.shape)
        (1000, 5)
    """
    try:
        # 使用传入参数或配置默认值
        cfg = cfg or config.data
        n_records = n_records or cfg.n_records
        n_students = n_students or cfg.n_students
        n_courses = n_courses or cfg.n_courses
        date_range_days = date_range_days or cfg.date_range_days
        random_seed = random_seed if random_seed is not None else cfg.random_seed
        
        logger.info(f"开始生成模拟数据: {n_records}条记录, {n_students}名学员, {n_courses}门课程")
        
        # 设置随机种子确保结果可复现
        np.random.seed(random_seed)
        
        # 生成学员ID和课程ID
        student_ids = [f'STU_{i:04d}' for i in range(1, n_students + 1)]
        course_ids = [f'COURSE_{i:03d}' for i in range(1, n_courses + 1)]
        
        # 生成日期范围
        end_date = datetime.now()
        start_date = end_date - timedelta(days=date_range_days)
        date_range = [start_date + timedelta(days=x) for x in range(date_range_days)]
        
        # 计算各类数据数量
        normal_count = int(n_records * cfg.normal_data_ratio)
        zero_count = int(n_records * cfg.zero_duration_ratio)
        abnormal_count = n_records - normal_count - zero_count
        
        # 生成学习时长数据
        durations = np.concatenate([
            np.random.randint(
                cfg.normal_duration_range[0], 
                cfg.normal_duration_range[1] + 1, 
                normal_count
            ),
            np.zeros(zero_count),
            np.random.randint(
                cfg.abnormal_duration_range[0], 
                cfg.abnormal_duration_range[1] + 1, 
                abnormal_count
            )
        ])
        
        # 生成数据字典
        data = {
            '学员ID': np.random.choice(student_ids, n_records),
            '课程ID': np.random.choice(course_ids, n_records),
            '学习时长': durations,
            '完成状态': np.random.choice(
                [0, 1], 
                n_records, 
                p=cfg.completion_prob
            ),
            '学习日期': np.random.choice(date_range, n_records)
        }
        
        df = pd.DataFrame(data)
        
        # 注入缺失值（确保不超过数据量）
        missing_duration_count = min(cfg.missing_value_count, len(df))
        missing_student_count = min(cfg.missing_student_count, len(df))
        
        if missing_duration_count > 0:
            missing_duration_idx = np.random.choice(df.index, missing_duration_count, replace=False)
            df.loc[missing_duration_idx, '学习时长'] = np.nan
        
        if missing_student_count > 0:
            missing_student_idx = np.random.choice(df.index, missing_student_count, replace=False)
            df.loc[missing_student_idx, '学员ID'] = np.nan
        
        # 添加重复记录
        duplicate_count = min(cfg.duplicate_count, len(df))
        if duplicate_count > 0:
            duplicates = df.sample(duplicate_count, replace=True)
            df = pd.concat([df, duplicates], ignore_index=True)
        
        logger.info(f"模拟数据生成完成: {len(df)}条记录")
        return df
        
    except Exception as e:
        logger.error(f"数据生成失败: {str(e)}")
        raise DataGenerationError(f"生成模拟数据时发生错误: {str(e)}") from e


def validate_dataframe(df: pd.DataFrame, required_columns: Optional[list] = None) -> bool:
    """验证DataFrame是否符合基本要求
    
    Args:
        df: 待验证的DataFrame
        required_columns: 必需列列表，默认使用配置值
    
    Returns:
        验证通过返回True，否则返回False
    
    Example:
        >>> df = pd.DataFrame({'a': [1, 2]})
        >>> validate_dataframe(df, ['a'])
        True
    """
    if df is None:
        logger.warning("验证失败: DataFrame为None")
        return False
    
    if not isinstance(df, pd.DataFrame):
        logger.warning(f"验证失败: 输入类型为{type(df)}，期望DataFrame")
        return False
    
    if df.empty:
        logger.warning("验证失败: DataFrame为空")
        return False
    
    required_columns = required_columns or config.cleaning.required_columns
    missing_cols = set(required_columns) - set(df.columns)
    
    if missing_cols:
        logger.warning(f"验证失败: 缺少必需列 {missing_cols}")
        return False
    
    return True


def clean_data(
    df: pd.DataFrame,
    min_duration: Optional[int] = None,
    max_duration: Optional[int] = None,
    required_columns: Optional[list] = None,
    cfg: Optional[DataCleaningConfig] = None
) -> pd.DataFrame:
    """清洗在线教育学习行为数据
    
    执行数据清洗流程：去重、处理缺失值、过滤异常时长、处理日期格式。
    返回清洗后的数据，并记录清洗过程的统计信息。
    
    Args:
        df: 原始学习行为数据DataFrame
        min_duration: 最小有效学习时长（分钟），默认使用配置值
        max_duration: 最大有效学习时长（分钟），默认使用配置值
        required_columns: 必填列列表，默认使用配置值
        cfg: 数据清洗配置对象，如提供则优先使用
    
    Returns:
        清洗后的DataFrame
    
    Raises:
        DataCleaningError: 数据清洗过程中发生错误或输入数据无效
    
    Example:
        >>> raw_df = generate_sample_data(n_records=100)
        >>> clean_df = clean_data(raw_df)
        >>> print(f"清洗后记录数: {len(clean_df)}")
    """
    try:
        # 参数验证
        if not validate_dataframe(df, required_columns):
            raise DataCleaningError("输入数据验证失败，请检查数据格式")
        
        # 使用配置值
        cfg = cfg or config.cleaning
        min_duration = min_duration if min_duration is not None else cfg.min_duration
        max_duration = max_duration if max_duration is not None else cfg.max_duration
        required_columns = required_columns or cfg.required_columns
        
        logger.info("=" * 60)
        logger.info("数据清洗开始...")
        logger.info("=" * 60)
        
        # 记录原始数据量
        original_count = len(df)
        logger.info(f"原始数据记录数: {original_count}")
        
        # 创建副本避免修改原始数据
        df_clean = df.copy()
        
        # 2.1 处理重复记录
        df_clean = df_clean.drop_duplicates()
        duplicate_removed = original_count - len(df_clean)
        logger.info(f"移除重复记录: {duplicate_removed} 条")
        
        # 2.2 处理缺失值
        missing_before = df_clean.isnull().any(axis=1).sum()
        df_clean = df_clean.dropna(subset=required_columns)
        missing_removed = missing_before - df_clean.isnull().any(axis=1).sum()
        logger.info(f"移除缺失值记录: {missing_removed} 条")
        
        # 2.3 清洗异常学习时长
        invalid_duration = ((df_clean['学习时长'] <= 0) | (df_clean['学习时长'] > max_duration)).sum()
        df_clean = df_clean[
            (df_clean['学习时长'] > 0) & (df_clean['学习时长'] <= max_duration)
        ]
        logger.info(f"移除异常学习时长记录: {invalid_duration} 条")
        
        # 2.4 处理日期格式
        df_clean['学习日期'] = pd.to_datetime(df_clean['学习日期'], errors='coerce')
        invalid_date = df_clean['学习日期'].isnull().sum()
        df_clean = df_clean.dropna(subset=['学习日期'])
        logger.info(f"移除无效日期记录: {invalid_date} 条")
        
        # 确保完成状态为整数
        df_clean['完成状态'] = df_clean['完成状态'].astype(int)
        
        # 清洗结果统计
        final_count = len(df_clean)
        removed_count = original_count - final_count
        retention_rate = final_count / original_count if original_count > 0 else 0
        
        logger.info("-" * 60)
        logger.info(f"清洗后有效数据记录数: {final_count}")
        logger.info(f"数据清洗完成，共移除: {removed_count} 条无效记录")
        logger.info(f"数据保留率: {retention_rate:.2%}")
        logger.info("=" * 60)
        
        if final_count == 0:
            logger.warning("警告: 清洗后数据为空，请检查原始数据质量")
        
        return df_clean
        
    except DataCleaningError:
        raise
    except Exception as e:
        logger.error(f"数据清洗失败: {str(e)}")
        raise DataCleaningError(f"清洗数据时发生错误: {str(e)}") from e


def load_data_from_csv(
    file_path: Union[str, Path],
    encoding: str = 'utf-8',
    **pandas_kwargs
) -> pd.DataFrame:
    """从CSV文件加载学习行为数据
    
    Args:
        file_path: CSV文件路径
        encoding: 文件编码，默认'utf-8'
        **pandas_kwargs: 传递给pd.read_csv的其他参数
    
    Returns:
        加载的DataFrame
    
    Raises:
        DataLoaderError: 文件不存在或读取失败
    
    Example:
        >>> df = load_data_from_csv('data/learning_data.csv')
    """
    try:
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise DataLoaderError(f"文件不存在: {file_path}")
        
        logger.info(f"从CSV加载数据: {file_path}")
        df = pd.read_csv(file_path, encoding=encoding, **pandas_kwargs)
        logger.info(f"成功加载 {len(df)} 条记录")
        
        return df
        
    except Exception as e:
        logger.error(f"加载CSV失败: {str(e)}")
        raise DataLoaderError(f"从CSV加载数据时发生错误: {str(e)}") from e


def save_data_to_csv(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    encoding: str = 'utf-8',
    index: bool = False,
    **pandas_kwargs
) -> None:
    """将数据保存到CSV文件
    
    Args:
        df: 待保存的DataFrame
        file_path: 目标文件路径
        encoding: 文件编码，默认'utf-8'
        index: 是否保存索引，默认False
        **pandas_kwargs: 传递给df.to_csv的其他参数
    
    Raises:
        DataLoaderError: 保存失败
    
    Example:
        >>> save_data_to_csv(df, 'output/clean_data.csv')
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"保存数据到CSV: {file_path}")
        df.to_csv(file_path, encoding=encoding, index=index, **pandas_kwargs)
        logger.info(f"成功保存 {len(df)} 条记录")
        
    except Exception as e:
        logger.error(f"保存CSV失败: {str(e)}")
        raise DataLoaderError(f"保存数据到CSV时发生错误: {str(e)}") from e


def get_cleaning_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> Dict[str, Any]:
    """获取数据清洗摘要信息
    
    Args:
        df_raw: 原始数据
        df_clean: 清洗后数据
    
    Returns:
        包含清洗统计信息的字典
    
    Example:
        >>> summary = get_cleaning_summary(raw_df, clean_df)
        >>> print(summary['retention_rate'])
    """
    original_count = len(df_raw)
    final_count = len(df_clean)
    removed_count = original_count - final_count
    retention_rate = final_count / original_count if original_count > 0 else 0
    
    return {
        'original_count': original_count,
        'final_count': final_count,
        'removed_count': removed_count,
        'retention_rate': retention_rate,
        'duplicate_removed': original_count - len(df_raw.drop_duplicates()),
        'columns': list(df_clean.columns),
    }
