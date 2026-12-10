"""Kronos 预测工具箱。

只做三件事，彼此解耦：
    client   —— 调用 kronos 容器 HTTP 服务，解析返回（不落盘）
    data     —— 按品种 + 起止时间读取连续合约行情（不涉及模型）
    runner   —— 命令行入口（predict_runner / evaluate_runner）
"""

from .client import KronosClient, KronosAPIError, PRICE_COLS, MAX_LOOKBACK
from .data import load_bars, resolve_contract, parse_symbol, DATA_ROOT

__all__ = [
    "KronosClient",
    "KronosAPIError",
    "PRICE_COLS",
    "MAX_LOOKBACK",
    "load_bars",
    "resolve_contract",
    "parse_symbol",
    "DATA_ROOT",
]
