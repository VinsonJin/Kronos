"""Kronos HTTP 客户端：只负责调用服务与解析返回。

设计原则
--------
* 不读行情文件、不落盘、不算指标 —— 只做 HTTP 交互
* 输入统一为 DataFrame（eob 索引 + 6 列），输出统一为 DataFrame
* 所有异常都抛 KronosAPIError，调用方决定要不要继续

服务端固定采样参数（T=1.0, top_k=0, top_p=0.9, sample_count=1），
所以同一输入多次调用结果会有小幅差异，这不是 bug。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import requests

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]

# Kronos-base 官方训练上下文；超过即分布外
MAX_LOOKBACK = 512

DEFAULT_API_URL = "http://127.0.0.1:18000"  # 宿主侧映射端口；容器内直连用 8000
DEFAULT_TIMEOUT = 300


class KronosAPIError(RuntimeError):
    """服务不可用、返回异常或数据不合法。"""


def _tz(series: pd.Series) -> pd.Series:
    """统一转成上海时区（tz-aware）。"""
    return pd.to_datetime(series, utc=True, errors="raise").dt.tz_convert(
        "Asia/Shanghai"
    )


class KronosClient:
    """常驻 kronos 服务的薄客户端。"""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        self.api_url = api_url.rstrip("/")
        self.timeout = int(timeout)

    # ------------------------------------------------------------------
    # 元信息
    # ------------------------------------------------------------------
    def health(self) -> dict:
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=10)
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            raise KronosAPIError(
                f"无法连接 Kronos 服务 {self.api_url}: {exc}"
            ) from exc

        if payload.get("status") != "ok":
            raise KronosAPIError(f"Kronos 服务未就绪: {payload}")

        return payload

    def info(self) -> dict:
        self.health()
        try:
            resp = requests.get(f"{self.api_url}/info", timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise KronosAPIError(f"读取 /info 失败: {exc}") from exc

    def check(self, lookback: int) -> dict:
        """校验服务可用性 + lookback 合法，返回 /info。"""
        info = self.info()

        if lookback <= 0:
            raise KronosAPIError(f"lookback 必须为正: {lookback}")

        if lookback > MAX_LOOKBACK:
            raise KronosAPIError(
                f"lookback={lookback} 超过 Kronos-base 训练上下文 "
                f"{MAX_LOOKBACK}，属分布外，结果不可信"
            )

        server_ctx = int(info.get("max_context", 0) or 0)
        if server_ctx and lookback > server_ctx:
            raise KronosAPIError(
                f"lookback={lookback} 超过服务端 max_context={server_ctx}"
            )

        return info

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def predict(
        self,
        history: pd.DataFrame,
        pred_len: int,
        lookback: Optional[int] = None,
        interval: int = 1,
        future_timestamps: Optional[Sequence] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        sample_count: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """对一段历史做预测。

        Parameters
        ----------
        history : DataFrame
            eob 索引（或 eob 列），含 PRICE_COLS 六列；只取最后 lookback 行
        pred_len : int
            预测未来多少根
        lookback : int, optional
            默认取 len(history)
        future_timestamps : sequence, optional
            目标时间戳；不给则由服务端按 interval 递推

        Returns
        -------
        DataFrame
            eob 索引 + 6 列预测值
        """
        if pred_len <= 0:
            raise KronosAPIError(f"pred_len 必须为正: {pred_len}")

        df = history.copy()

        if "eob" not in df.columns:
            if df.index.name in ("eob", "datetime"):
                df = df.reset_index().rename(columns={df.index.name: "eob"})
            else:
                raise KronosAPIError(
                    "history 缺少 eob 列（或 eob/datetime 索引）"
                )

        missing = [c for c in PRICE_COLS if c not in df.columns]
        if missing:
            raise KronosAPIError(f"history 缺少列: {missing}")

        if lookback is None:
            lookback = len(df)

        if len(df) < lookback:
            raise KronosAPIError(
                f"history 行数不足: {len(df)} < lookback {lookback}"
            )

        df = df.tail(lookback).reset_index(drop=True)

        records = []
        for row in df[["eob"] + PRICE_COLS].to_dict(orient="records"):
            values = {}
            for col in PRICE_COLS:
                value = float(row[col])
                if not np.isfinite(value):
                    raise KronosAPIError(f"history 列 {col} 存在非有限值")
                values[col] = value
            records.append(
                {"eob": _tz(pd.Series([row["eob"]])).iloc[0].isoformat(), **values}
            )

        payload = {
            "history": records,
            "pred_len": int(pred_len),
            "interval": int(interval),
            "lookback": int(lookback),
        }

        # 解码参数：None 表示用服务端默认
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if sample_count is not None:
            payload["sample_count"] = int(sample_count)
        if seed is not None:
            payload["seed"] = int(seed)

        if future_timestamps is not None:
            stamps = list(future_timestamps)
            if len(stamps) != pred_len:
                raise KronosAPIError(
                    f"future_timestamps 长度 {len(stamps)} != pred_len {pred_len}"
                )
            payload["future_timestamps"] = [
                ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                for ts in _tz(pd.Series(stamps))
            ]

        try:
            resp = requests.post(
                f"{self.api_url}/predict", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.Timeout as exc:
            raise KronosAPIError(
                f"预测请求超时（{self.timeout}s，lookback={lookback}）"
            ) from exc
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f"; body={exc.response.text[:500]}"
            raise KronosAPIError(f"预测请求失败: {exc}{detail}") from exc

        if not result.get("success"):
            raise KronosAPIError(f"服务返回失败: {result}")

        predictions = result.get("predictions")
        if not isinstance(predictions, list) or len(predictions) != pred_len:
            raise KronosAPIError(
                "预测条数异常: "
                f"期望 {pred_len}，实际 "
                f"{len(predictions) if isinstance(predictions, list) else 'invalid'}"
            )

        pred_df = pd.DataFrame(predictions)
        missing = [c for c in ["eob"] + PRICE_COLS if c not in pred_df.columns]
        if missing:
            raise KronosAPIError(f"返回缺少列: {missing}")

        pred_df["eob"] = _tz(pred_df["eob"])
        for col in PRICE_COLS:
            pred_df[col] = pd.to_numeric(pred_df[col], errors="coerce")

        if pred_df[PRICE_COLS].isna().any().any():
            raise KronosAPIError("返回的预测值存在 NaN")

        return pred_df.set_index("eob")[PRICE_COLS]

    # ------------------------------------------------------------------
    # 批量预测
    # ------------------------------------------------------------------
    def predict_batch(
        self,
        histories: list[pd.DataFrame],
        pred_len: int,
        lookback: Optional[int] = None,
        futures: Optional[list[Sequence]] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        sample_count: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> list[pd.DataFrame]:
        """一次请求预测多个窗口（所有窗口共用 lookback / pred_len）。"""
        if not histories:
            raise KronosAPIError("histories 不能为空")

        if lookback is None:
            lookback = len(histories[0])

        if futures is not None and len(futures) != len(histories):
            raise KronosAPIError(
                f"futures 长度 {len(futures)} != histories 长度 {len(histories)}"
            )

        items = []
        for idx, history in enumerate(histories):
            df = history
            if "eob" not in df.columns:
                if df.index.name in ("eob", "datetime"):
                    df = df.reset_index().rename(columns={df.index.name: "eob"})
                else:
                    raise KronosAPIError(f"第 {idx} 个窗口缺少 eob 列/索引")

            missing = [c for c in PRICE_COLS if c not in df.columns]
            if missing:
                raise KronosAPIError(f"第 {idx} 个窗口缺少列: {missing}")

            if len(df) < lookback:
                raise KronosAPIError(
                    f"第 {idx} 个窗口行数不足: {len(df)} < lookback {lookback}"
                )

            df = df.tail(lookback).reset_index(drop=True)
            records = []
            for row in df[["eob"] + PRICE_COLS].to_dict(orient="records"):
                values = {}
                for col in PRICE_COLS:
                    value = float(row[col])
                    if not np.isfinite(value):
                        raise KronosAPIError(f"第 {idx} 个窗口列 {col} 存在非有限值")
                    values[col] = value
                records.append(
                    {"eob": _tz(pd.Series([row["eob"]])).iloc[0].isoformat(), **values}
                )

            item = {"history": records}
            if futures is not None:
                stamps = list(futures[idx])
                if len(stamps) != pred_len:
                    raise KronosAPIError(
                        f"第 {idx} 个窗口 future 长度 {len(stamps)} != pred_len {pred_len}"
                    )
                item["future_timestamps"] = [
                    ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                    for ts in _tz(pd.Series(stamps))
                ]
            items.append(item)

        payload = {
            "items": items,
            "pred_len": int(pred_len),
            "interval": 1,
            "lookback": int(lookback),
        }

        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if sample_count is not None:
            payload["sample_count"] = int(sample_count)
        if seed is not None:
            payload["seed"] = int(seed)

        try:
            resp = requests.post(
                f"{self.api_url}/predict_batch", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.Timeout as exc:
            raise KronosAPIError(
                f"批量预测超时（{self.timeout}s，batch={len(items)}）"
            ) from exc
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f"; body={exc.response.text[:500]}"
            raise KronosAPIError(f"批量预测请求失败: {exc}{detail}") from exc

        if not result.get("success"):
            raise KronosAPIError(f"服务返回失败: {result}")

        return self._parse_batch(result, len(items), pred_len)

    # ------------------------------------------------------------------
    # 批量预测（列式快通道）
    # ------------------------------------------------------------------
    def _parse_batch(
        self, result: dict, n_items: int, pred_len: int
    ) -> list[pd.DataFrame]:
        if not result.get("success"):
            raise KronosAPIError(f"服务返回失败: {result}")

        results = result.get("results")
        if not isinstance(results, list) or len(results) != n_items:
            raise KronosAPIError(
                f"批量返回条数异常: 期望 {n_items}，实际 "
                f"{len(results) if isinstance(results, list) else 'invalid'}"
            )

        frames = []
        for idx, item in enumerate(results):
            predictions = item.get("predictions")
            if not isinstance(predictions, list) or len(predictions) != pred_len:
                raise KronosAPIError(f"第 {idx} 个窗口预测条数异常")

            frame = pd.DataFrame(predictions)
            missing = [c for c in ["eob"] + PRICE_COLS if c not in frame.columns]
            if missing:
                raise KronosAPIError(f"第 {idx} 个窗口返回缺少列: {missing}")

            frame["eob"] = _tz(frame["eob"])
            for col in PRICE_COLS:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            if frame[PRICE_COLS].isna().any().any():
                raise KronosAPIError(f"第 {idx} 个窗口预测值存在 NaN")

            frames.append(frame.set_index("eob")[PRICE_COLS])

        return frames

    def _decoding_fields(
        self,
        temperature, top_k, top_p, sample_count, seed
    ) -> dict:
        fields = {}
        if temperature is not None:
            fields["temperature"] = float(temperature)
        if top_k is not None:
            fields["top_k"] = int(top_k)
        if top_p is not None:
            fields["top_p"] = float(top_p)
        if sample_count is not None:
            fields["sample_count"] = int(sample_count)
        if seed is not None:
            fields["seed"] = int(seed)
        return fields

    def predict_batch_columns(
        self,
        columns_list: list[dict],
        pred_len: int,
        lookback: int,
        futures_iso: Optional[list[Sequence]] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        sample_count: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> list[pd.DataFrame]:
        """列式批量预测：columns_list 每项 = {eob:[...], open:[...], ...}。

        这是主路径：不做逐行 dict / pandas 构造，客户端只做 numpy 切片。
        """
        if not columns_list:
            raise KronosAPIError("columns_list 不能为空")

        items = []
        for idx, cols in enumerate(columns_list):
            item = {"history_columns": cols}
            if futures_iso is not None:
                stamps = list(futures_iso[idx])
                if len(stamps) != pred_len:
                    raise KronosAPIError(
                        f"第 {idx} 个窗口 future 长度 {len(stamps)} != pred_len {pred_len}"
                    )
                item["future_timestamps"] = [
                    ts if isinstance(ts, str) else str(ts) for ts in stamps
                ]
            items.append(item)

        payload = {
            "items": items,
            "pred_len": int(pred_len),
            "interval": 1,
            "lookback": int(lookback),
        }
        payload.update(
            self._decoding_fields(temperature, top_k, top_p, sample_count, seed)
        )

        try:
            resp = requests.post(
                f"{self.api_url}/predict_batch", json=payload, timeout=self.timeout
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.Timeout as exc:
            raise KronosAPIError(
                f"批量预测超时（{self.timeout}s，batch={len(items)}）"
            ) from exc
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f"; body={exc.response.text[:500]}"
            raise KronosAPIError(f"批量预测请求失败: {exc}{detail}") from exc

        return self._parse_batch(result, len(items), pred_len)

    def max_batch(self) -> int:
        """服务端允许的单次批量上限。"""
        info = self.info()
        return int(info.get("max_batch", 1) or 1)
