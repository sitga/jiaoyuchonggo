"""
在线教育学习行为数据分析系统 - 主入口模块

本模块为应用程序主入口，负责初始化配置、协调各层模块、
执行完整的数据分析流程。

Author: Education Analysis Team
Version: 2.0.0
Update: 2026-04-16
Python: >=3.8

Usage:
    # 运行完整分析流程
    python main.py
    
    # 仅生成数据
    python main.py --step generate
    
    # 从CSV加载数据并分析
    python main.py --input data/learning_data.csv

Quick Start:
    >>> from main import run_full_analysis, run_data_cleaning_only
    >>> results = run_full_analysis()
    >>> clean_data = run_data_cleaning_only(raw_df)
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Union

import pandas as pd
import matplotlib.pyplot as plt

# 导入各层模块
from config import config, AppConfig
from data_layer import (
    generate_sample_data,
    clean_data,
    load_data_from_csv,
    save_data_to_csv,
    DataGenerationError,
    DataCleaningError,
    DataLoaderError
)
from analysis_layer import (
    weekly_analysis,
    daily_analysis,
    AnalysisError
)
from visualization_layer import (
    plot_daily_trend,
    plot_completion_rate,
    setup_matplotlib,
    VisualizationError
)
from business_layer import (
    generate_business_analysis_report,
    export_report_to_file,
    BusinessAnalysisError
)


def setup_logging(
    level: Optional[str] = None,
    log_dir: Optional[str] = None,
    log_to_file: bool = True,
    log_to_console: bool = True
) -> logging.Logger:
    """配置日志系统
    
    设置日志级别、格式和输出目标（控制台和/或文件）。
    
    Args:
        level: 日志级别，默认使用配置值
        log_dir: 日志目录，默认使用配置值
        log_to_file: 是否输出到文件，默认True
        log_to_console: 是否输出到控制台，默认True
    
    Returns:
        配置好的logger实例
    
    Example:
        >>> logger = setup_logging(level='DEBUG')
        >>> logger.info("程序启动")
    """
    cfg = config.logging
    level = level or cfg.level
    log_dir = log_dir or config.paths.log_dir
    log_to_file = log_to_file and cfg.file_enabled
    log_to_console = log_to_console and cfg.console_enabled
    
    # 创建logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))
    
    # 清除现有处理器
    logger.handlers.clear()
    
    # 设置格式
    formatter = logging.Formatter(cfg.format, datefmt=cfg.date_format)
    
    # 控制台处理器
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 文件处理器
    if log_to_file:
        from logging.handlers import RotatingFileHandler
        
        log_path = Path(log_dir) / 'education_analysis.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def run_data_generation(
    n_records: Optional[int] = None,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """执行数据生成步骤
    
    生成模拟学习行为数据，可选择保存到CSV文件。
    
    Args:
        n_records: 记录数，默认使用配置值
        save_path: 保存路径，如提供则保存到CSV
    
    Returns:
        生成的DataFrame
    
    Raises:
        DataGenerationError: 数据生成失败
    
    Example:
        >>> df = run_data_generation(n_records=5000, save_path='./data/raw.csv')
    """
    logger = logging.getLogger(__name__)
    logger.info("[步骤1/7] 生成模拟学习行为数据...")
    
    df = generate_sample_data(n_records=n_records)
    
    if save_path:
        save_data_to_csv(df, save_path)
        logger.info(f"原始数据已保存到: {save_path}")
    
    return df


def run_data_cleaning_only(
    df: pd.DataFrame,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """仅执行数据清洗步骤
    
    对输入数据进行清洗，可选择保存清洗后的数据。
    
    Args:
        df: 原始数据DataFrame
        save_path: 保存路径，如提供则保存到CSV
    
    Returns:
        清洗后的DataFrame
    
    Raises:
        DataCleaningError: 数据清洗失败
    
    Example:
        >>> clean_df = run_data_cleaning_only(raw_df, save_path='./data/clean.csv')
    """
    logger = logging.getLogger(__name__)
    logger.info("[步骤2/7] 执行数据清洗...")
    
    df_clean = clean_data(df)
    
    if save_path:
        save_data_to_csv(df_clean, save_path)
        logger.info(f"清洗后数据已保存到: {save_path}")
    
    return df_clean


def run_weekly_analysis_only(df_clean: pd.DataFrame) -> pd.DataFrame:
    """仅执行周维度分析步骤
    
    Args:
        df_clean: 清洗后的数据
    
    Returns:
        周维度统计结果
    
    Example:
        >>> weekly_stats = run_weekly_analysis_only(df_clean)
    """
    logger = logging.getLogger(__name__)
    logger.info("[步骤3/7] 周维度统计分析...")
    
    return weekly_analysis(df_clean)


def run_daily_analysis_only(df_clean: pd.DataFrame) -> pd.DataFrame:
    """仅执行日维度分析步骤
    
    Args:
        df_clean: 清洗后的数据
    
    Returns:
        日维度统计结果
    
    Example:
        >>> daily_stats = run_daily_analysis_only(df_clean)
    """
    logger = logging.getLogger(__name__)
    logger.info("[步骤4/7] 日维度统计分析...")
    
    return daily_analysis(df_clean)


def run_visualization_only(
    daily_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
    show_charts: bool = False
) -> Dict[str, Any]:
    """仅执行可视化步骤
    
    生成每日趋势图和完成率饼图。
    
    Args:
        daily_stats: 日维度统计数据
        df_clean: 清洗后的数据
        show_charts: 是否显示图表窗口，默认False
    
    Returns:
        包含图表对象的字典
    
    Example:
        >>> charts = run_visualization_only(daily_stats, df_clean, show_charts=True)
    """
    logger = logging.getLogger(__name__)
    charts = {}
    
    # 绘制每日学习时长趋势图
    logger.info("[步骤5/7] 绘制每日学习时长趋势图...")
    fig_trend = plot_daily_trend(daily_stats)
    charts['daily_trend'] = fig_trend
    
    # 绘制课程完成率饼图
    logger.info("[步骤6/7] 绘制课程完成率饼图...")
    fig_pie = plot_completion_rate(df_clean)
    charts['completion_rate'] = fig_pie
    
    if show_charts:
        plt.show()
    
    return charts


def run_business_analysis_only(
    daily_stats: pd.DataFrame,
    weekly_stats: pd.DataFrame,
    df_clean: pd.DataFrame,
    export_path: Optional[str] = None
) -> str:
    """仅执行业务分析步骤
    
    生成业务分析报告，可选择导出到文件。
    
    Args:
        daily_stats: 日维度统计数据
        weekly_stats: 周维度统计数据
        df_clean: 清洗后的数据
        export_path: 导出路径，如提供则保存报告
    
    Returns:
        业务分析报告文本
    
    Example:
        >>> report = run_business_analysis_only(daily_stats, weekly_stats, df_clean, './report.txt')
    """
    logger = logging.getLogger(__name__)
    logger.info("[步骤7/7] 输出业务分析报告...")
    
    report = generate_business_analysis_report(daily_stats, weekly_stats, df_clean)
    
    if export_path:
        export_report_to_file(report, export_path)
        logger.info(f"业务分析报告已导出到: {export_path}")
    
    return report


def run_full_analysis(
    input_file: Optional[str] = None,
    n_records: Optional[int] = None,
    show_charts: bool = False,
    export_report: Optional[str] = None,
    save_clean_data: Optional[str] = None
) -> Dict[str, Any]:
    """执行完整的数据分析流程
    
    协调各层模块，执行从数据生成/加载到业务分析的完整流程。
    
    Args:
        input_file: 输入CSV文件路径，如提供则从文件加载数据
        n_records: 生成数据的记录数（仅在未提供input_file时有效）
        show_charts: 是否显示图表窗口，默认False
        export_report: 业务分析报告导出路径
        save_clean_data: 清洗后数据保存路径
    
    Returns:
        包含所有分析结果的字典：
        - clean_data: 清洗后的数据
        - weekly_stats: 周维度统计结果
        - daily_stats: 日维度统计结果
        - charts: 图表对象字典
        - report: 业务分析报告文本
    
    Raises:
        Exception: 分析过程中发生错误
    
    Example:
        >>> results = run_full_analysis(n_records=10000, show_charts=True)
        >>> print(results['report'])
    """
    logger = logging.getLogger(__name__)
    
    try:
        # 初始化
        setup_matplotlib()
        
        logger.info("=" * 70)
        logger.info("在线教育学习行为数据分析系统")
        logger.info("=" * 70)
        
        # 1. 数据生成或加载
        if input_file:
            logger.info(f"从文件加载数据: {input_file}")
            df = load_data_from_csv(input_file)
        else:
            df = run_data_generation(n_records=n_records)
        
        # 2. 数据清洗
        df_clean = run_data_cleaning_only(df, save_path=save_clean_data)
        
        # 3. 周维度统计
        weekly_stats = run_weekly_analysis_only(df_clean)
        
        # 4. 日维度统计
        daily_stats = run_daily_analysis_only(df_clean)
        
        # 5-6. 可视化
        charts = run_visualization_only(daily_stats, df_clean, show_charts=show_charts)
        
        # 7. 业务分析
        report = run_business_analysis_only(
            daily_stats, weekly_stats, df_clean,
            export_path=export_report
        )
        
        logger.info("=" * 70)
        logger.info("数据分析完成！所有结果已生成。")
        logger.info("=" * 70)
        
        return {
            'clean_data': df_clean,
            'weekly_stats': weekly_stats,
            'daily_stats': daily_stats,
            'charts': charts,
            'report': report
        }
        
    except (DataGenerationError, DataCleaningError, DataLoaderError,
            AnalysisError, VisualizationError, BusinessAnalysisError) as e:
        logger.error(f"分析流程执行失败: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"未知错误: {str(e)}")
        raise


def parse_arguments() -> argparse.Namespace:
    """解析命令行参数
    
    Returns:
        解析后的参数命名空间
    """
    parser = argparse.ArgumentParser(
        description='在线教育学习行为数据分析系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行完整分析（生成模拟数据）
  python main.py
  
  # 从CSV文件加载数据
  python main.py --input data/learning_data.csv
  
  # 仅执行数据清洗
  python main.py --step clean --input data/raw.csv --output data/clean.csv
  
  # 显示图表窗口
  python main.py --show-charts
  
  # 导出业务分析报告
  python main.py --export-report output/report.txt
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        help='输入CSV文件路径'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='清洗后数据输出路径'
    )
    
    parser.add_argument(
        '--step',
        choices=['full', 'generate', 'clean', 'analyze', 'visualize'],
        default='full',
        help='执行步骤: full=完整流程, generate=仅生成数据, clean=仅清洗, analyze=仅分析, visualize=仅可视化'
    )
    
    parser.add_argument(
        '--n-records',
        type=int,
        default=None,
        help='生成数据的记录数（默认使用配置值）'
    )
    
    parser.add_argument(
        '--show-charts',
        action='store_true',
        help='显示图表窗口'
    )
    
    parser.add_argument(
        '--export-report',
        type=str,
        help='业务分析报告导出路径'
    )
    
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default=None,
        help='日志级别'
    )
    
    return parser.parse_args()


def main() -> int:
    """主函数
    
    程序入口点，解析参数并执行相应操作。
    
    Returns:
        退出码：0表示成功，1表示失败
    """
    args = parse_arguments()
    
    # 设置日志
    setup_logging(level=args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        if args.step == 'full':
            # 执行完整流程
            run_full_analysis(
                input_file=args.input,
                n_records=args.n_records,
                show_charts=args.show_charts,
                export_report=args.export_report,
                save_clean_data=args.output
            )
            
        elif args.step == 'generate':
            # 仅生成数据
            df = run_data_generation(
                n_records=args.n_records,
                save_path=args.output
            )
            logger.info(f"数据生成完成，共 {len(df)} 条记录")
            
        elif args.step == 'clean':
            # 仅清洗数据
            if not args.input:
                logger.error("数据清洗步骤需要提供 --input 参数")
                return 1
            df = load_data_from_csv(args.input)
            clean_df = run_data_cleaning_only(df, save_path=args.output)
            logger.info(f"数据清洗完成，保留 {len(clean_df)} 条记录")
            
        elif args.step == 'analyze':
            # 仅执行分析
            if not args.input:
                logger.error("分析步骤需要提供 --input 参数")
                return 1
            df = load_data_from_csv(args.input)
            clean_df = run_data_cleaning_only(df)
            weekly_stats = run_weekly_analysis_only(clean_df)
            daily_stats = run_daily_analysis_only(clean_df)
            report = run_business_analysis_only(
                daily_stats, weekly_stats, clean_df,
                export_path=args.export_report
            )
            logger.info("分析完成")
            
        elif args.step == 'visualize':
            # 仅执行可视化
            if not args.input:
                logger.error("可视化步骤需要提供 --input 参数")
                return 1
            df = load_data_from_csv(args.input)
            clean_df = run_data_cleaning_only(df)
            daily_stats = run_daily_analysis_only(clean_df)
            run_visualization_only(daily_stats, clean_df, show_charts=args.show_charts)
            logger.info("可视化完成")
        
        return 0
        
    except Exception as e:
        logger.error(f"程序执行失败: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
