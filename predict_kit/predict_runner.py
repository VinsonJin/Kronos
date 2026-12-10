#!/usr/bin/env python3
"""按品种 + 起止时间做 Kronos 预测，结果落盘。

只做一件事：给定品种和时间区间，对该区间内每 N 根 bar 取一个预测起点，
调用 kronos 服务预测未来 pred_len 根，把结果写成 parquet（长表）+ manifest。

不做评估（见 evaluate_runner.py），不读全量 77 个 CSV（一次只碰一个品种）。

示例
----
# 单点预测：只对区间最后一根预测
python predict_runner.py --contract zn --start "2026-11-20 09:00" \\
    --end "2026-11-26 23:00" --max-origins 1

# 滚动预测：区间内每 60 根取一个起点，最多 50 个
python predict_runner.py --contract zn --start "2026-11-20 09:00" \\
    --end "2026-11-26 23:00" --stride 60 --max-origins 50
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kronos_kit.client import MAX_LOOKBACK, PRICE_COLS, KronosAPIError, KronosClient
from kronos_kit.data import as_bars, load_bars, resolve_contract, to_shanghai_ts
from kronos_kit.sessions import (
    SESSION_TITLES,
    describe_sessions,
    label_session,
    session_start_positions,
)

DEFAULT_OUT_DIR = "/data/work/kronos/kronos_results"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kronos 按品种/时间区间预测并落盘"
    )
    p.add_argument("--contract", required=True, help="品种代码，如 zn / SHFE_ZN / SHFE.ZN")
    p.add_argument("--start", default=None, help="起始时间（含），如 '2026-11-20 09:00'")
    p.add_argument("--end", default=None, help="结束时间（含）；省略=数据最后一根")
    p.add_argument("--lookback", type=int, default=512, help=f"历史窗口，上限 {MAX_LOOKBACK}")
    p.add_argument("--pred-len", type=int, default=5, help="预测未来多少根")
    p.add_argument("--stride", type=int, default=1, help="每 N 根 bar 取一个预测起点")
    p.add_argument("--max-origins", type=int, default=0, help="最多取多少个起点；0=不限")
    p.add_argument("--source", default="csv", choices=["csv", "pkl"], help="行情来源")
    p.add_argument("--api-url", default="http://127.0.0.1:18000", help="宿主侧 18000；容器内直连 8000")
    p.add_argument("--api-timeout", type=int, default=300)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", default="", help="输出文件名附加标记")
    p.add_argument("--temperature", type=float, default=None, help="温度；默认用服务端值(0.7)")
    p.add_argument("--top-k", type=int, default=None, help="0=关闭 1=贪心(确定性)；默认用服务端值(1)")
    p.add_argument("--top-p", type=float, default=None, help="核采样阈值；默认用服务端值(0.9)")
    p.add_argument("--sample-count", type=int, default=None, help="并行采样路径数；默认用服务端值(1)")
    p.add_argument("--seed", type=int, default=None, help="固定随机种子（有随机抽样时才有意义）")
    p.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="一次请求送多少个窗口（>1 走 /predict_batch；显存紧时保持 1）",
    )
    p.add_argument(
        "--flush-every",
        type=int,
        default=2000,
        help="每跑多少起点落盘一个 part 文件（0=只在结束时落盘）",
    )
    p.add_argument(
        "--session-opens",
        action="store_true",
        help="只在各交易时段开盘处取预测起点（日盘/10:30/下午/夜盘）",
    )
    p.add_argument(
        "--opens-offset",
        type=int,
        default=0,
        help="除开盘本身外，再取开盘后第 1..K 根作为起点（默认 0=只取开盘）",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不调用模型")
    return p


def select_origins(
    eob: pd.Series,
    start_ts: pd.Timestamp | None,
    lookback: int,
    pred_len: int,
    stride: int,
    max_origins: int,
) -> list[int]:
    """返回可用作预测起点的行号（history=前 lookback 根，target=后 pred_len 根）。"""
    n = len(eob)
    low = lookback
    high = n - pred_len  # 含

    if high < low:
        return []

    candidates = list(range(low, high + 1, max(1, stride)))

    if start_ts is not None:
        positions = eob.searchsorted(start_ts, side="left")
        # origin 行号 i 对应的历史末根是 i-1，要求它不早于 start
        candidates = [i for i in candidates if (i - 1) >= positions]

    if max_origins and len(candidates) > max_origins:
        idx = np.linspace(0, len(candidates) - 1, max_origins)
        candidates = [candidates[int(round(i))] for i in idx]

    # 去重保序
    return list(dict.fromkeys(candidates))


def main() -> int:
    args = build_parser().parse_args()

    if args.lookback > MAX_LOOKBACK:
        raise SystemExit(
            f"lookback={args.lookback} 超过 Kronos-base 训练上下文 {MAX_LOOKBACK}"
        )
    if args.pred_len <= 0 or args.stride <= 0:
        raise SystemExit("pred-len / stride 必须为正")

    meta = resolve_contract(args.contract)
    print(f"合约: {meta['contract']}  品种代码: {meta['code']}")
    print(f"数据文件: {meta['path'].name} (source={args.source})")

    end_ts = to_shanghai_ts(args.end) if args.end else None
    start_ts = to_shanghai_ts(args.start) if args.start else None

    bars = load_bars(args.contract, end=end_ts, source=args.source)
    print(f"已载入 bar 数: {len(bars):,}  {bars.index[0]} → {bars.index[-1]}")

    vector = as_bars(bars)          # numpy 价格矩阵 + 预序列化时间戳
    bar_values = vector.values
    eob_iso = vector.eob_iso

    origins = select_origins(
        bars.index.to_series().reset_index(drop=True),
        start_ts,
        args.lookback,
        args.pred_len,
        args.stride,
        args.max_origins,
    )

    # 会话开盘位置 -> 标签（全量模式下也保留，便于事后按开盘切分统计）
    open_map = {
        pos: label_session(bars.index[pos])
        for pos in session_start_positions(bars.index)
    }
    session_labels: dict[int, str] = {}

    if args.session_opens:
        open_positions = sorted(open_map)
        wanted: list[int] = []
        for pos in open_positions:
            for k in range(args.opens_offset + 1):
                idx = pos + k
                if idx >= len(bars):
                    break
                wanted.append(idx)
                session_labels[idx] = (
                    open_map[pos] if k == 0 else f"{open_map[pos]}+{k}"
                )

        low = args.lookback
        high = len(bars) - args.pred_len
        wanted = [i for i in wanted if low <= i <= high]

        if start_ts is not None:
            positions = bars.index.to_series().searchsorted(start_ts, side="left")
            wanted = [i for i in wanted if (i - 1) >= positions]

        wanted = sorted(set(wanted))

        if args.max_origins and len(wanted) > args.max_origins:
            sel = np.linspace(0, len(wanted) - 1, args.max_origins)
            wanted = [wanted[int(round(i))] for i in sel]

        origins = wanted

        print("\n会话分布（全量数据）：")
        print(describe_sessions(bars.index)[["label", "title", "count"]].to_string(index=False))

    if not origins:
        raise SystemExit("区间内没有可用的预测起点（历史长度或数据不足）")

    print(
        f"预测起点数: {len(origins)}  "
        f"首个: {bars.index[origins[0]]}  末个: {bars.index[origins[-1]]}"
    )
    print(
        f"预计调用 {len(origins)} 次；模型 lookback={args.lookback} "
        f"pred_len={args.pred_len}"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("[dry-run] 不调用模型，退出")
        return 0

    client = KronosClient(api_url=args.api_url, timeout=args.api_timeout)
    info = client.check(args.lookback)
    batch_size = max(1, min(args.batch_size, int(info.get("max_batch", 1) or 1))) if args.batch_size > 1 else 1
    print(
        f"服务: {info.get('model')} device={info.get('device')} "
        f"max_context={info.get('max_context')} max_batch={info.get('max_batch')}"
    )
    if batch_size != args.batch_size:
        print(f"批量被服务端限制为 {batch_size}")

    # ---- 文件名（提前算，供分块落盘/断点续跑）----
    start_label = bars.index[origins[0]]
    end_label = bars.index[origins[-1]]
    stamp = (
        f"{meta['code']}_{start_label:%Y%m%d%H%M}_{end_label:%Y%m%d%H%M}"
        f"_L{args.lookback}_P{args.pred_len}_S{args.stride}"
    )
    if args.tag:
        stamp = f"{stamp}_{args.tag}"

    final_path = out_dir / f"{stamp}.parquet"
    if final_path.exists():
        print(f"已有完整结果，跳过: {final_path.name}")
        return 0

    # ---- 断点续跑：读已有 part，跳过覆盖到的起点 ----
    parts = sorted(out_dir.glob(f"{stamp}.part*.parquet"))
    covered: set[pd.Timestamp] = set()
    if parts:
        for part in parts:
            try:
                covered.update(pd.read_parquet(part, columns=["origin_eob"])["origin_eob"])
            except Exception:
                pass
        print(f"发现 {len(parts)} 个 part，已覆盖 {len(covered)} 个起点，继续续跑")

    todo = [o for o in origins if bars.index[o - 1] not in covered]
    if not todo:
        print("所有起点已完成，直接合并")
    print(f"本轮到跑起点数: {len(todo)}")

    part_idx = len(parts)
    buffer: list[pd.DataFrame] = []
    failures = 0
    done = 0

    def flush_buffer() -> None:
        nonlocal buffer, part_idx
        if not buffer:
            return
        part_path = out_dir / f"{stamp}.part{part_idx:04d}.parquet"
        frame = pd.concat(buffer, ignore_index=True) if len(buffer) > 1 else buffer[0]
        frame.to_parquet(part_path, index=False)
        print(f"  已落盘 {part_path.name}（{len(frame)} 行）", flush=True)
        buffer = []
        part_idx += 1

    def build_batch_frame(group, preds, bases) -> pd.DataFrame:
        """向量化组装：整批一次成表，不逐行 append dict。"""
        k = len(group)
        h_len = args.pred_len
        origin_iso = [eob_iso[o - 1] for o in group]
        target_iso = [eob_iso[o:o + h_len] for o in group]

        data = {
            "contract": np.repeat(meta["contract"], k * h_len),
            "product": np.repeat(meta["code"], k * h_len),
            "origin_eob": np.repeat(origin_iso, h_len),
            "session": np.repeat(
                [session_labels.get(o, open_map.get(o, "")) for o in group], h_len
            ),
            "is_session_open": np.repeat(
                np.array([int(o in open_map) for o in group], dtype=np.int8), h_len
            ),
            "horizon": np.tile(np.arange(1, h_len + 1, dtype=np.int8), k),
            "target_eob": np.array([ts for lst in target_iso for ts in lst]),
            "base_close": np.repeat(np.asarray(bases, dtype=np.float64), h_len),
        }
        for col in PRICE_COLS:
            data[f"pred_{col}"] = np.concatenate(
                [pred[col].to_numpy(dtype=np.float64) for pred in preds]
            )

        frame = pd.DataFrame(data)
        # 时间列保持 tz-aware datetime，与 evaluate_runner / 旧结果口径一致
        for col in ("origin_eob", "target_eob"):
            frame[col] = pd.to_datetime(frame[col], utc=True).dt.tz_convert("Asia/Shanghai")
        return frame

    chunk = batch_size
    for start in range(0, len(todo), chunk):
        group = todo[start:start + chunk]

        # 向量化切片：纯 numpy，不走 pandas
        columns_list, futures, bases = [], [], []
        for origin in group:
            columns_list.append(vector.as_columns(origin, args.lookback))
            futures.append(vector.future(origin, args.pred_len))
            bases.append(float(bar_values[origin - 1, 3]))  # close 列

        try:
            preds = client.predict_batch_columns(
                columns_list,
                pred_len=args.pred_len,
                lookback=args.lookback,
                futures_iso=futures,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                sample_count=args.sample_count,
                seed=args.seed,
            )
        except KronosAPIError as exc:
            failures += len(group)
            done += len(group)
            print(f"  [{done}/{len(todo)}] 失败 @ {bars.index[group[0] - 1]}: {exc}")
            if failures >= 5 and failures >= 0.2 * max(done, 1):
                flush_buffer()
                raise SystemExit("失败率过高，中止")
            continue

        buffer.append(build_batch_frame(group, preds, bases))
        done += len(group)

        if args.flush_every and done // args.flush_every != (done - len(group)) // args.flush_every:
            flush_buffer()

        if done % max(20, chunk) < chunk or done >= len(todo):
            print(
                f"  [{done}/{len(todo)}] {bars.index[group[-1] - 1]} "
                f"base={bases[-1]:.2f} pred_close_1={preds[0]['close'].iloc[0]:.2f}"
                f" (batch={chunk})",
                flush=True,
            )

    if buffer:
        flush_buffer()

    # ---- 合并 part ----
    parts = sorted(out_dir.glob(f"{stamp}.part*.parquet"))
    if not parts:
        raise SystemExit("没有任何预测结果")

    result = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    result = result.drop_duplicates(subset=["origin_eob", "horizon"])
    result.sort_values(["origin_eob", "horizon"], inplace=True)
    result.reset_index(drop=True, inplace=True)
    result.to_parquet(final_path, index=False)

    for part in parts:
        part.unlink()

    parquet_path = final_path

    manifest = {
        "contract": meta["contract"],
        "product": meta["code"],
        "requested_start": args.start,
        "requested_end": args.end,
        "actual_first_origin": str(start_label),
        "actual_last_origin": str(end_label),
        "data_first_bar": str(bars.index[0]),
        "data_last_bar": str(bars.index[-1]),
        "lookback": args.lookback,
        "pred_len": args.pred_len,
        "stride": args.stride,
        "max_origins": args.max_origins,
        "session_opens": args.session_opens,
        "opens_offset": args.opens_offset,
        "n_origins": len(origins),
        "n_rows": len(result),
        "failures": failures,
        "data_source": args.source,
        "decoding": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "sample_count": args.sample_count,
            "seed": args.seed,
            "note": "null 表示使用服务端默认值",
        },
        "model": info.get("model"),
        "device": info.get("device"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prediction_file": parquet_path.name,
    }
    manifest_path = out_dir / f"{stamp}.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n完成")
    print(f"  预测行数: {len(result):,}  起点数: {len(origins)}  失败: {failures}")
    print(f"  预测文件: {parquet_path}")
    print(f"  元信息:   {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
