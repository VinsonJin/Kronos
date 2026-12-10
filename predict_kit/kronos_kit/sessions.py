"""会话（交易时段）切分：从数据本身推断开盘时点，不硬编码交易时间。

为什么不用硬编码时间表：
    金融期货 09:30/13:00 开盘、商品 09:00/13:30，夜盘结束时间还有 23:00/01:00/02:30 三档；
    数据里已经有答案 —— 相邻 bar 间隔明显变大处就是一次开盘。
"""

from __future__ import annotations

import pandas as pd

# 相邻 bar 间隔超过该值即视为跨会话（10:15→10:30 的 15 分钟短休也会被识别）
SESSION_GAP_MINUTES = 10

# 按开盘小时归类
SESSION_LABELS = {
    9: "open_day",        # 商品 09:00 / 金融 09:30
    10: "open_am_resume",  # 商品 10:30 短休后（金融无）
    13: "open_pm",        # 商品 13:30 / 金融 13:00
    21: "open_night",     # 夜盘 21:00
}

SESSION_TITLES = {
    "open_day": "日盘开盘(09:00/09:30)",
    "open_am_resume": "上午短休后(10:30)",
    "open_pm": "下午开盘(13:30/13:00)",
    "open_night": "夜盘开盘(21:00)",
}


def label_session(ts: pd.Timestamp) -> str:
    return SESSION_LABELS.get(ts.hour, f"open_{ts.hour:02d}")


def session_start_positions(
    index: pd.DatetimeIndex, gap_minutes: int = SESSION_GAP_MINUTES
) -> list[int]:
    """返回每个交易时段第一根 bar 的位置（0 表示数据首根，首根不视为开盘）。"""
    if len(index) < 2:
        return []

    gaps = index.to_series().diff().dt.total_seconds() / 60.0
    positions = [i for i in range(1, len(index)) if gaps.iloc[i] > gap_minutes]
    return positions


def describe_sessions(index: pd.DatetimeIndex) -> pd.DataFrame:
    """统计各会话开盘时点的数量与首个/末个时间。"""
    positions = session_start_positions(index)
    rows = [{"pos": p, "eob": index[p], "label": label_session(index[p])} for p in positions]
    if not rows:
        return pd.DataFrame(columns=["pos", "eob", "label"])
    df = pd.DataFrame(rows)
    summary = (
        df.groupby("label")
        .agg(count=("pos", "size"), first=("eob", "min"), last=("eob", "max"))
        .reset_index()
    )
    summary["title"] = summary["label"].map(SESSION_TITLES).fillna(summary["label"])
    return summary
