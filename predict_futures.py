import os
import re
import glob
import argparse
import traceback

import numpy as np
import pandas as pd
import requests


PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]


# ============================================================
# HTTP API
# ============================================================

def check_api(api_url, lookback):
    """检查常驻 Kronos 服务是否可用，以及 lookback 是否超过服务端上限。"""
    base_url = api_url.rstrip("/")

    try:
        health_response = requests.get(
            f"{base_url}/health",
            timeout=10
        )
        health_response.raise_for_status()
        health = health_response.json()

        if health.get("status") != "ok":
            raise RuntimeError(f"Kronos API is not healthy: {health}")

        info_response = requests.get(
            f"{base_url}/info",
            timeout=10
        )
        info_response.raise_for_status()
        info = info_response.json()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot connect to Kronos API at {base_url}: {exc}"
        ) from exc

    max_context = int(info.get("max_context", 0))
    if max_context and lookback > max_context:
        raise ValueError(
            f"lookback={lookback} exceeds server max_context={max_context}"
        )

    print(f"Kronos API: {base_url}")
    print(f"Model: {info.get('model', 'unknown')}")
    print(f"Device: {info.get('device', 'unknown')}")
    print(f"Server max_context: {max_context}")

    return base_url


def call_predict_api(
    api_url,
    history_df,
    pred_len,
    interval,
    lookback,
    future_timestamps=None,
    timeout=300
):
    """把历史行情发送给常驻模型服务，并将预测结果还原为 DataFrame。"""
    if len(history_df) < lookback:
        raise ValueError(
            f"Insufficient history for API: {len(history_df)} < {lookback}"
        )

    history = history_df.tail(lookback).copy()
    required = ["eob"] + PRICE_COLS
    missing = [col for col in required if col not in history.columns]
    if missing:
        raise ValueError(f"Missing API history columns: {missing}")

    # 将 pandas / numpy 类型转换成 JSON 原生类型。
    records = []
    for row in history[required].to_dict(orient="records"):
        timestamp = pd.Timestamp(row["eob"])
        record = {"eob": timestamp.isoformat()}
        for col in PRICE_COLS:
            value = float(row[col])
            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite value in history column {col}"
                )
            record[col] = value
        records.append(record)

    payload = {
        "history": records,
        "pred_len": int(pred_len),
        "interval": int(interval),
        "lookback": int(lookback)
    }

    if future_timestamps is not None:
        payload["future_timestamps"] = [
            pd.Timestamp(ts).isoformat()
            for ts in future_timestamps
        ]

    try:
        response = requests.post(
            f"{api_url}/predict",
            json=payload,
            timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Kronos API request timed out after {timeout}s"
        ) from exc
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f"; response={exc.response.text[:1000]}"
        raise RuntimeError(f"Kronos API request failed: {exc}{detail}") from exc

    if not result.get("success"):
        raise RuntimeError(f"Kronos API returned unsuccessful result: {result}")

    predictions = result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != pred_len:
        raise RuntimeError(
            "Unexpected prediction count from API: "
            f"expected {pred_len}, got "
            f"{len(predictions) if isinstance(predictions, list) else 'invalid'}"
        )

    pred_df = pd.DataFrame(predictions)
    missing_pred = [col for col in ["eob"] + PRICE_COLS if col not in pred_df]
    if missing_pred:
        raise RuntimeError(
            f"Kronos API response missing columns: {missing_pred}"
        )

    pred_df["eob"] = pd.to_datetime(
        pred_df["eob"], utc=True, errors="coerce"
    ).dt.tz_convert("Asia/Shanghai")

    for col in PRICE_COLS:
        pred_df[col] = pd.to_numeric(pred_df[col], errors="coerce")

    if pred_df[["eob"] + PRICE_COLS].isna().any().any():
        raise RuntimeError("Kronos API returned invalid prediction values")

    return pred_df.set_index("eob")[PRICE_COLS]


# ============================================================
# 数据读取与清洗
# ============================================================

def load_csv(csv_path):
    print(f"\nReading: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["symbol", "eob"] + PRICE_COLS
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()

    # 解析带时区的时间，统一转换为上海时区。
    df["eob"] = pd.to_datetime(
        df["eob"],
        utc=True,
        errors="coerce"
    )
    df["eob"] = df["eob"].dt.tz_convert("Asia/Shanghai")

    for col in PRICE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["symbol", "eob"] + PRICE_COLS)
    df["symbol"] = df["symbol"].astype(str)

    return df


# ============================================================
# 单个合约预测
# ============================================================

def predict_one(
    api_url,
    df,
    pred_len,
    interval,
    lookback,
    timeout
):
    df = df.sort_values("eob")
    df = df.drop_duplicates(
        subset=["eob"],
        keep="last"
    ).reset_index(drop=True)

    if len(df) < max(10, lookback):
        raise ValueError(
            f"Insufficient history: {len(df)} bars"
        )

    history = df.iloc[-lookback:].copy()

    return call_predict_api(
        api_url=api_url,
        history_df=history,
        pred_len=pred_len,
        interval=interval,
        lookback=lookback,
        timeout=timeout
    )


# ============================================================
# 历史滚动窗口评估
# ============================================================

def evaluate_one(
    api_url,
    df,
    symbol,
    pred_len,
    lookback,
    eval_samples,
    eval_stride,
    timeout
):
    df = df.sort_values("eob")
    df = df.drop_duplicates(
        subset=["eob"],
        keep="last"
    ).reset_index(drop=True)

    n = len(df)

    if n < lookback + pred_len:
        print(
            f"[SKIP EVAL] {symbol}: "
            f"not enough historical data"
        )
        return [], None

    # 选取靠近数据末尾的历史评估窗口。
    start = max(
        lookback,
        n - eval_samples * eval_stride - pred_len
    )

    origins = list(
        range(start, n - pred_len + 1, eval_stride)
    )

    # 确保包含最近一个可评估时间点。
    last_origin = n - pred_len
    if last_origin not in origins:
        origins.append(last_origin)

    if len(origins) > eval_samples:
        indices = np.linspace(
            0,
            len(origins) - 1,
            eval_samples,
            dtype=int
        )
        origins = [origins[i] for i in indices]

    details = []

    print(
        f"\nEvaluating {symbol}: "
        f"{len(origins)} historical windows"
    )

    for sample_no, origin in enumerate(origins, 1):
        # 只使用预测起点之前的数据。
        history = df.iloc[
            max(0, origin - lookback):origin
        ].copy()

        actual = df.iloc[
            origin:origin + pred_len
        ].copy()

        if len(history) < 10 or len(actual) != pred_len:
            continue

        baseline_close = float(history["close"].iloc[-1])
        y_timestamp = actual["eob"].reset_index(drop=True)

        try:
            pred = call_predict_api(
                api_url=api_url,
                history_df=history,
                pred_len=pred_len,
                interval=1,
                lookback=lookback,
                future_timestamps=y_timestamp,
                timeout=timeout
            )

            pred_close = pred["close"].to_numpy(dtype=float)
            actual_close = actual["close"].to_numpy(dtype=float)

            for h in range(pred_len):
                p = pred_close[h]
                a = actual_close[h]

                if not np.isfinite(p) or not np.isfinite(a):
                    continue

                abs_error = abs(p - a)
                pct_error = (
                    abs_error / abs(a) * 100
                    if a != 0 else np.nan
                )

                pred_direction = np.sign(p - baseline_close)
                actual_direction = np.sign(a - baseline_close)
                direction_correct = (
                    pred_direction == actual_direction
                )

                details.append({
                    "symbol": symbol,
                    "sample": sample_no,
                    "origin_time": str(history["eob"].iloc[-1]),
                    "target_time": str(actual["eob"].iloc[h]),
                    "horizon": h + 1,
                    "baseline_close": baseline_close,
                    "pred_close": p,
                    "actual_close": a,
                    "abs_error": abs_error,
                    "pct_error": pct_error,
                    "direction_correct": int(direction_correct)
                })

            print(
                f"  Window {sample_no}/{len(origins)} "
                f"OK: {history['eob'].iloc[-1]}"
            )

        except Exception as exc:
            print(f"  Window {sample_no} failed: {exc}")

    if not details:
        return details, None

    result_df = pd.DataFrame(details)
    valid = result_df[
        np.isfinite(result_df["abs_error"])
    ]

    if valid.empty:
        return details, None

    errors = valid["abs_error"].to_numpy()

    summary = {
        "symbol": symbol,
        "eval_windows": len(origins),
        "eval_points": len(valid),
        "pred_len": pred_len,
        "close_mae": float(np.mean(errors)),
        "close_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "close_mape_pct": float(valid["pct_error"].mean()),
        "direction_accuracy_pct": float(
            valid["direction_correct"].mean() * 100
        )
    }

    return details, summary


# ============================================================
# 文件名处理
# ============================================================

def safe_name(name):
    return re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(name)
    )


# ============================================================
# 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Kronos batch prediction and evaluation via HTTP API"
    )

    parser.add_argument(
        "--data-dir",
        default="/data/futures/continuous"
    )
    parser.add_argument(
        "--output-dir",
        default="/app/kronos_results"
    )
    parser.add_argument(
        "--pattern",
        default="*.csv"
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=5
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=1
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=512
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=10
    )
    parser.add_argument(
        "--eval-stride",
        type=int,
        default=60
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:18000",
        help="Kronos HTTP API base URL"
    )
    parser.add_argument(
        "--api-timeout",
        type=int,
        default=300,
        help="HTTP prediction request timeout in seconds"
    )
    parser.add_argument(
        "--no-evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.pred_len <= 0 or args.lookback <= 0:
        raise ValueError("pred-len and lookback must be positive")

    if (
        args.interval <= 0
        or args.eval_samples <= 0
        or args.eval_stride <= 0
        or args.api_timeout <= 0
    ):
        raise ValueError(
            "interval, eval-samples, eval-stride and api-timeout "
            "must be positive"
        )

    api_url = check_api(args.api_url, args.lookback)

    files = sorted(
        glob.glob(
            os.path.join(args.data_dir, args.pattern)
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {args.data_dir}"
        )

    print("=" * 60)
    print("KRONOS BATCH PREDICTION")
    print("=" * 60)
    print(f"CSV files: {len(files)}")
    print(f"Prediction length: {args.pred_len}")
    print(f"Interval: {args.interval} minute(s)")
    print(f"Lookback: {args.lookback}")
    print(f"Evaluation samples: {args.eval_samples}")
    print(f"API URL: {api_url}")

    all_details = []
    all_summaries = []
    success_count = 0
    fail_count = 0

    # 避免不同 CSV 中相同 symbol 输出文件相互覆盖。
    for csv_path in files:
        try:
            data = load_csv(csv_path)
            symbols = sorted(
                data["symbol"].dropna().unique()
            )

            print(
                f"\nFile: {os.path.basename(csv_path)} "
                f"| Symbols: {len(symbols)}"
            )

            for symbol in symbols:
                try:
                    symbol_df = data[
                        data["symbol"] == symbol
                    ].copy()

                    symbol_df = symbol_df.sort_values(
                        "eob"
                    ).reset_index(drop=True)

                    print("\n" + "-" * 50)
                    print(f"Processing: {symbol}")
                    print(f"History bars: {len(symbol_df)}")

                    # 1. 当前最新行情预测。
                    prediction = predict_one(
                        api_url,
                        symbol_df,
                        args.pred_len,
                        args.interval,
                        args.lookback,
                        args.api_timeout
                    )

                    output_name = (
                        safe_name(os.path.basename(csv_path))
                        .replace(".csv", "")
                        + "_"
                        + safe_name(symbol)
                        + "_prediction.csv"
                    )

                    prediction_path = os.path.join(
                        args.output_dir,
                        output_name
                    )

                    prediction.to_csv(
                        prediction_path,
                        index=True,
                        index_label="eob"
                    )

                    print("\nPrediction:")
                    print(prediction)
                    print(f"Saved: {prediction_path}")

                    # 2. 历史准确率评估。
                    if not args.no_evaluate:
                        details, summary = evaluate_one(
                            api_url,
                            symbol_df,
                            symbol,
                            args.pred_len,
                            args.lookback,
                            args.eval_samples,
                            args.eval_stride,
                            args.api_timeout
                        )

                        all_details.extend(details)

                        if summary is not None:
                            all_summaries.append(summary)
                            print("\nEvaluation:")
                            print(summary)

                    success_count += 1

                except Exception as exc:
                    fail_count += 1
                    print(f"\n[FAILED] {symbol}: {exc}")
                    traceback.print_exc()

        except Exception as exc:
            fail_count += 1
            print(f"\n[FILE FAILED] {csv_path}: {exc}")
            traceback.print_exc()

    # ========================================================
    # 保存评估结果。
    # ========================================================

    if all_details:
        detail_path = os.path.join(
            args.output_dir,
            "evaluation_detail.csv"
        )

        pd.DataFrame(all_details).to_csv(
            detail_path,
            index=False
        )

        print(f"\nEvaluation details saved: {detail_path}")

    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)

        summary_path = os.path.join(
            args.output_dir,
            "evaluation_summary.csv"
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print("\n========== Evaluation Summary ==========")
        print(summary_df.to_string(index=False))
        print(f"\nSummary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("BATCH FINISHED")
    print("=" * 60)
    print(f"Successful symbols: {success_count}")
    print(f"Failed symbols/files: {fail_count}")


if __name__ == "__main__":
    main()
