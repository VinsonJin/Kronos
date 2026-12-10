#!/usr/bin/env python3
"""只做评估：读 predict_runner 落盘的预测结果，对齐真实行情后算指标。

不调用模型、不读 CSV 全量列表；只按预测文件里出现的品种取各自行情。

指标口径
--------
* mae / rmse / mape：close 价格误差
* bias：平均 (pred - actual)，正=系统性高估
* up_share：实际上涨占比 —— 这是"永远看涨"策略的准确率，作为参照线
* dir_acc：方向准确率 = sign(pred_close - base_close) == sign(actual_close - base_close)
* dir_acc_sig：只统计 |实际涨跌| >= min_move_bp 的样本（剔除近乎平盘的噪声）
* flat_pred：模型预测与基准价完全相等的占比（这些样本无法判方向，已剔除）

判读要点：dir_acc 必须同时看 up_share —— 若 up_share=52% 而 dir_acc=52%，
说明模型只是在押注上涨，没有增量信息。

示例
----
python evaluate_runner.py --pred /data/work/kronos/kronos_results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kronos_kit.data import load_bars

DEFAULT_OUT_DIR = "/data/work/kronos/kronos_results"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kronos 预测效果评估")
    p.add_argument("--pred", required=True, help="预测 parquet 文件或所在目录")
    p.add_argument("--source", default="csv", choices=["csv", "pkl"])
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--min-move-bp",
        type=float,
        default=2.0,
        help="显著波动阈值(bp)，方向准确率只统计超过该阈值的样本",
    )
    p.add_argument("--by-horizon", action="store_true", help="额外输出逐 horizon 明细")
    p.add_argument("--by-session", action="store_true", help="按交易时段（日盘/10:30/下午/夜盘）拆分统计")
    return p


def collect_files(target: Path) -> list[Path]:
    """预测文件：目录模式下只认 predict_runner 产出的 parquet，跳过评估产物。"""
    if target.is_dir():
        files = [
            p
            for p in sorted(target.glob("*.parquet"))
            if not p.name.startswith("eval_")
        ]
    else:
        files = [target]

    files = [f for f in files if f.suffix == ".parquet"]
    if not files:
        raise SystemExit(f"未找到预测文件: {target}")
    return files


def load_predictions(files: list[Path]) -> pd.DataFrame:
    frames = []
    for path in files:
        df = pd.read_parquet(path)
        df["prediction_file"] = path.name
        frames.append(df)
        print(f"读取预测: {path.name} ({len(df):,} 行)")
    data = pd.concat(frames, ignore_index=True)

    for col in ("origin_eob", "target_eob"):
        data[col] = pd.to_datetime(data[col], utc=True).dt.tz_convert("Asia/Shanghai")

    return data


def attach_actual(pred: pd.DataFrame, source: str) -> pd.DataFrame:
    """按 target_eob 对齐真实 close。"""
    out = []
    for contract, group in pred.groupby("contract", sort=True):
        last_target = group["target_eob"].max()
        bars = load_bars(contract, end=last_target, source=source)
        actual = bars[["close"]].rename(columns={"close": "actual_close"})
        merged = group.merge(
            actual, left_on="target_eob", right_index=True, how="left"
        )
        missing = int(merged["actual_close"].isna().sum())
        if missing:
            print(f"[WARN] {contract}: {missing} 行未匹配到真实 close，已剔除")
        merged = merged.dropna(subset=["actual_close"])
        out.append(merged)

    if not out:
        raise SystemExit("没有任何预测能与真实行情对齐")

    return pd.concat(out, ignore_index=True)


def add_flags(df: pd.DataFrame, min_move_bp: float) -> pd.DataFrame:
    df = df.copy()
    df["move"] = df["actual_close"] - df["base_close"]
    df["move_bp"] = df["move"] / df["base_close"] * 1e4
    df["error"] = df["pred_close"] - df["actual_close"]
    df["abs_error"] = df["error"].abs()
    df["pct_error"] = df["abs_error"] / df["actual_close"] * 100

    df["actual_dir"] = np.sign(df["move"])
    df["pred_dir"] = np.sign(df["pred_close"] - df["base_close"])

    df["is_flat_pred"] = df["pred_dir"] == 0
    df["is_sig"] = df["move_bp"].abs() >= abs(min_move_bp)
    df["dir_correct"] = df["pred_dir"] == df["actual_dir"]
    return df


def summarize(df: pd.DataFrame, label: str) -> dict:
    n = len(df)
    if n == 0:
        return {}

    graded = df[~df["is_flat_pred"]]
    sig = df[df["is_sig"]]

    def acc(frame: pd.DataFrame) -> float:
        return float(frame["dir_correct"].mean() * 100) if len(frame) else np.nan

    up_share = float((df["actual_dir"] > 0).mean() * 100)

    return {
        "group": label,
        "n": n,
        "close_mae": float(df["abs_error"].mean()),
        "close_rmse": float(np.sqrt((df["error"] ** 2).mean())),
        "close_mape_pct": float(df["pct_error"].mean()),
        "bias": float(df["error"].mean()),
        "up_share_pct": up_share,
        "dir_acc_pct": acc(graded),
        "dir_acc_sig_pct": acc(sig[~sig["is_flat_pred"]]),
        "n_sig": int(len(sig)),
        "flat_pred_pct": float(df["is_flat_pred"].mean() * 100),
        "edge_vs_up_pct": acc(graded) - up_share,
    }


def main() -> int:
    args = build_parser().parse_args()

    files = collect_files(Path(args.pred))
    pred = load_predictions(files)
    merged = attach_actual(pred, args.source)
    merged = add_flags(merged, args.min_move_bp)

    print(
        f"\n对齐样本: {len(merged):,} 行  "
        f"{merged['contract'].nunique()} 个品种  "
        f"{merged['origin_eob'].nunique()} 个预测起点"
    )

    summary_rows = []
    for contract, group in merged.groupby("contract", sort=True):
        summary_rows.append(summarize(group, f"{contract} | 全部 horizon"))

    summary_rows.append(summarize(merged, "ALL | 全部 horizon"))

    summary = pd.DataFrame(summary_rows)

    out_dir = Path(args.out_dir) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    contracts = sorted(merged["contract"].unique())
    name = "_".join(c.replace(".", "") for c in contracts)[:80]

    summary_path = out_dir / f"eval_summary_{name}.csv"
    summary.to_csv(summary_path, index=False)

    detail_cols = [
        "contract",
        "product",
        "origin_eob",
        "session",
        "horizon",
        "target_eob",
        "base_close",
        "pred_close",
        "actual_close",
        "move",
        "move_bp",
        "error",
        "pred_dir",
        "actual_dir",
        "dir_correct",
        "is_sig",
        "is_flat_pred",
    ]
    detail_path = out_dir / f"eval_detail_{name}.parquet"
    merged[detail_cols].to_parquet(detail_path, index=False)

    print("\n========== 汇总 ==========")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    if args.by_session and "session" in merged.columns and merged["session"].astype(str).str.len().gt(0).any():
        rows = []
        for session, group in merged.groupby("session", sort=True):
            rows.append(summarize(group, f"{session} | 全部 horizon"))
            for horizon, sub in group.groupby("horizon", sort=True):
                rows.append(summarize(sub, f"{session} | h={int(horizon)}"))
        session_df = pd.DataFrame(rows)
        session_path = out_dir / f"eval_by_session_{name}.csv"
        session_df.to_csv(session_path, index=False)
        print(f"\n按交易时段: {session_path}")
        only_all = session_df[session_df["group"].str.contains("全部 horizon")]
        print(only_all.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    if args.by_horizon:
        rows = []
        for contract, group in merged.groupby("contract", sort=True):
            for horizon, sub in group.groupby("horizon", sort=True):
                rows.append(summarize(sub, f"{contract} | h={int(horizon)}"))
        horizon_df = pd.DataFrame(rows)
        horizon_path = out_dir / f"eval_by_horizon_{name}.csv"
        horizon_df.to_csv(horizon_path, index=False)
        print(f"\n逐 horizon 结果: {horizon_path}")

    print(f"\n汇总: {summary_path}")
    print(f"明细: {detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
