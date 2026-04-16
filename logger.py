"""
日志模块 - 提供统一的日志管理功能

该模块提供：
- 统一的日志配置
- 控制台和文件输出支持
- 日志级别控制

作者: Education Analysis Team
版本: 1.0.0
更新时间: 2026-04-16
"""

import logging
import os
from typing import Optional
from pathlib import Path

from config import LogConfig, PathConfig


def setup_logger(
    name: str = 'education_analysis',
    log_config: Optional[LogConfig] = None,
    path_config: Optional[PathConfig] = None
) -> logging.Logger:
    """
    设置并返回日志记录器
    
    Args:
        name: 日志记录器名称
        log_config: 日志配置对象
        path_config: 路径配置对象
        
    Returns:
        logging.Logger: 配置好的日志记录器
        
    Example:
        >>> logger = setup_logger('my_module')
        >>> logger.info('这是一条日志信息')
    """
    log_config = log_config or LogConfig()
    path_config = path_config or PathConfig()
    
    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, log_config.log_level.upper()))
    
    formatter = logging.Formatter(
        fmt=log_config.log_format,
        datefmt=log_config.date_format
    )
    
    if log_config.console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, log_config.log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if log_config.file_output:
        log_dir = Path(path_config.log_dir)
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"无法创建日志目录 {log_dir}: {e}")
        
        log_path = log_dir / path_config.log_filename
        file_handler = logging.FileHandler(
            log_path,
            mode='a',
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, log_config.log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = 'education_analysis') -> logging.Logger:
    """
    获取已配置的日志记录器
    
    Args:
        name: 日志记录器名称
        
    Returns:
        logging.Logger: 日志记录器实例
    """
    return logging.getLogger(name)


class LoggerMixin:
    """日志混入类，为类提供日志功能"""
    
    _logger: Optional[logging.Logger] = None
    
    @property
    def logger(self) -> logging.Logger:
        """
        获取日志记录器
        
        Returns:
            logging.Logger: 日志记录器实例
        """
        if self._logger is None:
            self._logger = get_logger(self.__class__.__module__)
        return self._logger
