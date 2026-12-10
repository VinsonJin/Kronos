"""行情读取：按品种 + 起止时间取数据，不涉及模型。

口径与 StrategySimulator（Tools/tools.py::read_em_main_contract_data）保持一致：
    contract = 'SHFE.ZN'   品种代码 = 'zn'
数据默认取 FuturesData 的原始 CSV（永远最新），可选 pkl 缓存（更快但可能滞后）。
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DATA_ROOT = Path("/data/work/codeup/FuturesData/em_data/continuous")

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]

CONTINUOUS_RE = re.compile(r"^[A-Z]+$")
DATED_RE = re.compile(r"^[A-Z]+\d{3,4}$")

TZ = "Asia/Shanghai"


def parse_symbol(raw_symbol) -> tuple[str, str, str, bool]:
    """'SHFE.ZN' / 'SHFE_ZN' / 'zn' -> (exchange, product, contract, is_continuous)."""
    text = str(raw_symbol).strip().upper()
    if not text:
        raise ValueError("Empty symbol")

    if "." in text:
        exchange, product = text.split(".", 1)
    elif "_" in text:
        exchange, product = text.rsplit("_", 1)
    else:
        exchange, product = "", text

    exchange, product = exchange.strip(), product.strip()
    if not product:
        raise ValueError(f"Cannot parse product from symbol: {raw_symbol}")

    if CONTINUOUS_RE.match(product):
        is_continuous = True
    elif DATED_RE.match(product):
        is_continuous = False
    else:
        raise ValueError(f"Unexpected product '{product}' in {raw_symbol}")

    contract = f"{exchange}.{product}" if exchange else product
    return exchange, product, contract, is_continuous


@lru_cache(maxsize=1)
def _file_index() -> dict[str, tuple[str, str, Path]]:
    """product(小写) -> (exchange, PRODUCT, csv 路径)。"""
    index: dict[str, tuple[str, str, Path]] = {}
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"行情目录不存在: {DATA_ROOT}")

    for path in sorted(DATA_ROOT.glob("*_60s.csv")):
        stem = path.name[: -len("_60s.csv")]
        if "_" not in stem:
            continue
        exchange, product = stem.rsplit("_", 1)
        index[product.lower()] = (exchange.upper(), product.upper(), path)

    if not index:
        raise FileNotFoundError(f"{DATA_ROOT} 下没有 *_60s.csv")

    return index


def resolve_contract(contract: str) -> dict:
    """把 'zn' / 'SHFE_ZN' / 'SHFE.ZN' 解析成具体数据文件。"""
    exchange, product, contract_name, is_continuous = parse_symbol(contract)

    if not is_continuous:
        raise ValueError(f"需要品种代码而非单合约: {contract}")

    index = _file_index()
    key = product.lower()

    if key not in index:
        raise FileNotFoundError(
            f"未找到品种 '{product}' 的数据（{DATA_ROOT}）"
        )

    file_exchange, file_product, path = index[key]

    if exchange and exchange != file_exchange:
        raise ValueError(
            f"交易所不匹配: 传入 {exchange}，数据文件是 {file_exchange}"
        )

    return {
        "exchange": file_exchange,
        "product": file_product,
        "contract": f"{file_exchange}.{file_product}",
        "code": file_product.lower(),
        "path": path,
    }


def _to_shanghai(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_convert(TZ)


def _read_csv(path: Path, contract: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["symbol"] + PRICE_COLS + ["eob"],
    )

    parts = df["symbol"].astype(str).str.upper().str.split(".", n=1, expand=True)
    product_col = parts[1] if parts.shape[1] > 1 else parts[0]
    keep = (product_col == contract.split(".")[1]) & product_col.str.isalpha()

    dropped = int((~keep).sum())
    if dropped:
        print(f"[INFO] {path.name}: 跳过 {dropped} 条非本品种/单合约行", file=sys.stderr)

    df = df.loc[keep].copy()
    df["eob"] = _to_shanghai(df["eob"])
    df = df.dropna(subset=["eob"] + PRICE_COLS)

    for col in PRICE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=PRICE_COLS)
    df = df[["eob"] + PRICE_COLS]

    return df


def _read_pkl(path_pkl: Path) -> pd.DataFrame:
    df = pd.read_pickle(path_pkl)
    df = df.sort_index()

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(TZ)
    else:
        idx = idx.tz_convert(TZ)

    df = df.copy()
    df.index = idx
    df.index.name = "eob"

    missing = [c for c in PRICE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"pkl 缺少列: {missing}")

    return df.reset_index()[["eob"] + PRICE_COLS]


def to_shanghai_ts(value) -> pd.Timestamp:
    """把字符串/naive Timestamp 统一成 Asia/Shanghai 时区。"""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(TZ)
    return ts.tz_convert(TZ)


def load_bars(
    contract: str,
    start: Optional[str | pd.Timestamp] = None,
    end: Optional[str | pd.Timestamp] = None,
    warmup_bars: int = 0,
    source: str = "csv",
) -> pd.DataFrame:
    """读取某品种在 [start, end] 内的 1 分钟 K 线。

    warmup_bars：在 start 之前额外多取多少根（用于 lookback 预热）。
    返回 DataFrame：eob 索引（Asia/Shanghai, tz-aware）+ 6 列。
    """
    meta = resolve_contract(contract)
    path = meta["path"]

    if source == "pkl":
        candidate = path.with_name(path.name.replace("_60s.csv", "_em.pkl"))
        if not candidate.exists():
            raise FileNotFoundError(f"pkl 不存在: {candidate}")
        df = _read_pkl(candidate)
    elif source == "csv":
        df = _read_csv(path, meta["contract"])
    else:
        raise ValueError(f"未知 source: {source}")

    df = df.sort_values("eob").drop_duplicates("eob").reset_index(drop=True)

    if start is not None:
        start_ts = to_shanghai_ts(start)
        pos = int(df["eob"].searchsorted(start_ts, side="left"))
        begin = max(0, pos - int(warmup_bars))
        df = df.iloc[begin:].reset_index(drop=True)
    else:
        start_ts = None

    if end is not None:
        end_ts = to_shanghai_ts(end)
        df = df[df["eob"] <= end_ts].reset_index(drop=True)

    if df.empty:
        raise ValueError(
            f"{meta['contract']} 在 [{start}, {end}] 无数据"
        )

    return df.set_index("eob")


class Bars:
    """向量化行情容器：numpy 价格矩阵 + 预先序列化的时间戳字符串。

    这样每次取窗口只是 numpy 切片，避免 pandas 的 per-origin 开销。
    """

    __slots__ = ("index", "values", "eob_iso")

    def __init__(self, df: pd.DataFrame):
        self.index = df.index
        self.values = df[PRICE_COLS].to_numpy(dtype=np.float64)
        self.eob_iso = [ts.isoformat() for ts in df.index]

    def __len__(self) -> int:
        return len(self.index)

    def window(self, origin: int, lookback: int):
        """返回 (价格 ndarray[lookback, 6], eob 字符串 list[lookback])。"""
        return self.values[origin - lookback:origin], self.eob_iso[origin - lookback:origin]

    def future(self, origin: int, pred_len: int) -> list[str]:
        return self.eob_iso[origin:origin + pred_len]

    def as_columns(self, origin: int, lookback: int) -> dict:
        """列式 payload（6 个价格数组 + eob 数组），比逐行 dict 快得多。"""
        block = self.values[origin - lookback:origin]
        payload = {"eob": self.eob_iso[origin - lookback:origin]}
        for i, col in enumerate(PRICE_COLS):
            payload[col] = block[:, i].tolist()
        return payload


def as_bars(df: pd.DataFrame) -> Bars:
    return Bars(df)
