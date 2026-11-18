# -*- coding: utf-8 -*-
"""
统一的日志配置模块
用于配置项目的日志级别，减少冗余输出
"""

import logging
import sys


def setup_logging(level=logging.INFO, verbose=False):
    """
    配置项目的日志系统
    
    Args:
        level: 主日志级别，默认 INFO
        verbose: 是否启用详细模式（DEBUG），默认 False
    """
    # 如果启用详细模式，使用 DEBUG 级别
    if verbose:
        level = logging.DEBUG
    
    # 配置根日志记录器
    logging.basicConfig(
        format='[%(asctime)s][%(levelname)5s][%(name)s] %(message)s',
        level=level,
        stream=sys.stdout,
        force=True  # 强制重新配置
    )
    
    # 设置第三方库的日志级别为 WARNING，减少冗余输出
    third_party_loggers = [
        'watchdog',           # 文件监控
        'watchdog.observers', # 文件监控
        'inotify_buffer',     # inotify 缓冲区
        'urllib3',            # HTTP 库
        'requests',           # HTTP 库
        'aiohttp',            # 异步 HTTP 库
        'tenacity',           # 重试库
        'asyncio',            # 异步 IO
        'PIL',                # 图像处理
        'matplotlib',         # 图表库
    ]
    
    for logger_name in third_party_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    
    # 设置项目内部模块的日志级别
    project_loggers = {
        'dramachain_agent.utils.retry': logging.INFO,           # 重试信息保持 INFO
        'dramachain_agent.utils.rate_limiter': logging.INFO,    # 速率限制保持 INFO
        'dramachain_agent.tools': logging.INFO,                 # 工具模块
        'dramachain_agent.agents': logging.INFO,                # Agent 模块
        'dramachain_agent.pipelines': logging.INFO,             # Pipeline 模块
    }
    
    for logger_name, logger_level in project_loggers.items():
        if verbose:
            # 详细模式下，使用 DEBUG
            logging.getLogger(logger_name).setLevel(logging.DEBUG)
        else:
            logging.getLogger(logger_name).setLevel(logger_level)
    
    # 记录日志配置完成
    logger = logging.getLogger(__name__)
    logger.info(f"日志系统已配置: level={logging.getLevelName(level)}, verbose={verbose}")
    
    return logging.getLogger()


def get_logger(name):
    """
    获取指定名称的日志记录器
    
    Args:
        name: 日志记录器名称（通常使用 __name__）
        
    Returns:
        logging.Logger 实例
    """
    return logging.getLogger(name)


# 默认配置（当模块被导入时）
# 可以通过调用 setup_logging() 来重新配置
if not logging.getLogger().hasHandlers():
    setup_logging()

