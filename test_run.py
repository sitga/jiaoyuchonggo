"""
重构后代码功能验证脚本
"""
import matplotlib
matplotlib.use('Agg')

from main import run_full_analysis

print('开始运行完整分析流程...')
results = run_full_analysis(n_records=5000)
print('分析完成!')
print(f"清洗后数据: {len(results['clean_data'])} 条")
print(f"周维度统计: {len(results['weekly_stats'])} 周")
print(f"日维度统计: {len(results['daily_stats'])} 天")
print('完整分析流程测试通过!')
