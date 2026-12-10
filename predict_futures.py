import os
import re
import glob
import argparse
import traceback

import numpy as np
import pandas as pd
import requests


PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]

# 品种代码（连续合约，如 ZN/CU/TA）与带月份的单合约（如 cu2512）
CONTINUOUS_PRODUCT_RE = re.compile(r"^[A-Z]+$")
DATED_PRODUCT_RE = re.compile(r"^[A-Z]+\d{3,4}$")

# Kronos-base 官方训练上下文长度；超过该值属分布外，默认锁死。
DEFAULT_LOOKBACK = 512
MAX_LOOKBACK = 512

# 预测/评估输出目录（容器内路径，宿主机挂载 /data/work/kronos/kronos_results）
DEFAULT_OUTPUT_DIR = "/data/kronos_results"
DEFAULT_API_URL = "http://127.0.0.1:8000"


def parse_symbol(raw_symbol):
    """把行情里的合约标识统一成 StrategySimulator 口径。

    兼容三种写法：'SHFE.ZN' / 'SHFE_ZN' / 'zn'。
    返回 (exchange, product, contract, is_continuous)，其中：
        contract = 'SHFE.ZN'  ← 与 Tools.tools.read_em_main_contract_data
                                生成的 df['contract'] 列完全一致
        product  = 'ZN'       ← 品种代码（StrategySimulator CLI 用小写 'zn'）
        is_continuous         ← False 表示带月份的单合约（如 SHFE.cu2512）
    """
    text = str(raw_symbol).strip().upper()

    if not text:
        raise ValueError("Empty symbol")

    if "." in text:
        exchange, product = text.split(".", 1)
    elif "_" in text:
        exchange, product = text.rsplit("_", 1)
    else:
        exchange, product = "", text

    exchange = exchange.strip()
    product = product.strip()

    if not product:
        raise ValueError(f"Cannot parse product code from symbol: {raw_symbol}")

    if CONTINUOUS_PRODUCT_RE.match(product):
        is_continuous = True
    elif DATED_PRODUCT_RE.match(product):
        is_continuous = False
    else:
        raise ValueError(
            f"Unexpected product code '{product}' in symbol: {raw_symbol}"
        )

    contract = f"{exchange}.{product}" if exchange else product

    return exchange, product, contract, is_continuous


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

    if lookback > MAX_LOOKBACK:
        print(
            f"[WARN] lookback={lookback} 超过 Kronos-base 训练上下文 "
            f"{MAX_LOOKBACK}，属分布外，结果不可信"
        )

    print(f"Kronos API: {base_url}")
    print(f"Model: {info.get('model', 'unknown')}")
    print(f"Device: {info.get('device', 'unknown')}")
    print(f"Server max_context: {max_context}")
    print(f"Effective lookback: {lookback}")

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

    # 统一到 StrategySimulator 口径：contract=SHFE.ZN, product=ZN
    parsed = []
    for raw in df["symbol"]:
        try:
            parsed.append(parse_symbol(raw))
        except ValueError:
            parsed.append(None)

    unknown = sorted({s for s, p in zip(df["symbol"], parsed) if p is None})
    if unknown:
        print(f"[WARN] 无法解析的 symbol，已跳过: {unknown}")

    df = df.assign(_parsed=parsed)
    df = df[df["_parsed"].notna()].copy()

    if df.empty:
        raise ValueError("No parsable symbol in CSV")

    df["exchange"] = [p[0] for p in df["_parsed"]]
    df["product"] = [p[1] for p in df["_parsed"]]
    df["contract"] = [p[2] for p in df["_parsed"]]
    df["is_continuous"] = [p[3] for p in df["_parsed"]]

    # 部分连续合约 CSV 混入了带月份的单合约行，只保留连续合约
    dated = int((~df["is_continuous"]).sum())
    if dated:
        samples = (
            df.loc[~df["is_continuous"], "symbol"]
            .unique()[:3]
            .tolist()
        )
        print(
            f"[INFO] 跳过非连续（带月份）合约行 {dated} 条，如 {samples}"
        )

    df = df[df["is_continuous"]].drop(columns=["_parsed", "is_continuous"])

    if df.empty:
        raise ValueError("No continuous contract rows in CSV")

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
    product,
    contract,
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
                    "contract": contract,
                    "product": product,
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
        "contract": contract,
        "product": product,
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
        default=DEFAULT_OUTPUT_DIR,
        help="容器内输出目录（挂载自宿主 /data/work/kronos/kronos_results）"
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
        default=DEFAULT_LOOKBACK,
        help=(
            f"历史窗口长度，默认且上限 {MAX_LOOKBACK}"
            "（Kronos-base 训练上下文；超过属分布外）"
        )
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
        default=DEFAULT_API_URL,
        help=(
            "Kronos HTTP API base URL。容器内跑用 8000；"
            "宿主上跑用 127.0.0.1:18000"
        )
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
    parser.add_argument(
        "--allow-long-lookback",
        action="store_true",
        help=(
            f"解除 {MAX_LOOKBACK} 上限（不推荐；"
            "Kronos-base 训练上下文就是这个长度，更长属分布外）"
        )
    )

    args = parser.parse_args()

    if args.lookback > MAX_LOOKBACK and not args.allow_long_lookback:
        raise ValueError(
            f"lookback={args.lookback} 超过安全上限 {MAX_LOOKBACK}："
            "Kronos-base 训练上下文就是 512，更长属分布外，结果不可信。"
            "确实要试请显式加 --allow-long-lookback"
        )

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
    print(f"Output dir: {args.output_dir}")
    print(f"API URL: {api_url}")

    all_details = []
    all_summaries = []
    success_count = 0
    fail_count = 0
    skip_count = 0

    # 同一品种可能出现在多个 CSV 中，按 contract 去重，避免输出相互覆盖。
    processed_contracts = set()

    for csv_path in files:
        try:
            data = load_csv(csv_path)

            meta_df = (
                data[["contract", "product", "exchange"]]
                .drop_duplicates()
                .sort_values("contract")
            )

            print(
                f"\nFile: {os.path.basename(csv_path)} "
                f"| Symbols: {len(meta_df)}"
            )

            for _, meta in meta_df.iterrows():
                contract = meta["contract"]
                product = meta["product"]
                exchange = meta["exchange"]

                if contract in processed_contracts:
                    skip_count += 1
                    print(f"\n[SKIP] {contract}: 已在其他 CSV 中处理")
                    continue

                processed_contracts.add(contract)

                try:
                    symbol_df = data[
                        data["contract"] == contract
                    ].copy()

                    symbol_df = symbol_df.sort_values(
                        "eob"
                    ).reset_index(drop=True)

                    print("\n" + "-" * 50)
                    print(f"Processing: {contract} (product={product.lower()})")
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

                    # 2. 历史准确率评估。
                    details, summary = [], None

                    if not args.no_evaluate:
                        details, summary = evaluate_one(
                            api_url,
                            symbol_df,
                            contract,
                            product.lower(),
                            contract,
                            args.pred_len,
                            args.lookback,
                            args.eval_samples,
                            args.eval_stride,
                            args.api_timeout
                        )

                        all_details.extend(details)

                        if summary is not None:
                            all_summaries.append(summary)

                    # 3. 写入结果：文件名用 <EXCHANGE>_<PRODUCT>，
                    #    与 FuturesData 的 SHFE_ZN_60s.csv 同一套命名。
                    stem = (
                        f"{exchange}_{product}"
                        if exchange
                        else f"{product}"
                    )

                    output_name = f"{safe_name(stem)}_prediction.csv"

                    prediction_path = os.path.join(
                        args.output_dir,
                        output_name
                    )

                    # 首列合约标识，与 StrategySimulator 的 contract 列对齐。
                    prediction_out = prediction.copy()
                    prediction_out.insert(0, "contract", contract)
                    prediction_out.insert(1, "product", product.lower())

                    prediction_out.to_csv(
                        prediction_path,
                        index=True,
                        index_label="eob"
                    )

                    print("\nPrediction:")
                    print(prediction)
                    print(f"Saved: {prediction_path}")

                    if summary is not None:
                        print("\nEvaluation:")
                        print(summary)

                    success_count += 1

                except Exception as exc:
                    fail_count += 1
                    print(f"\n[FAILED] {contract}: {exc}")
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
    print(f"Skipped (duplicate contract): {skip_count}")
    print(f"Failed symbols/files: {fail_count}")


if __name__ == "__main__":
    main()
