#!/usr/bin/env bash
# 全品种「交易时段开盘」预测 + 评估（串行，可断点续跑：已有结果文件则跳过）
#
# 口径：
#   区间 2026-08-01 → 数据末尾（约 4 个月）
#   起点 = 各时段开盘（日盘 09:00/09:30、10:30、下午 13:30/13:00、夜盘 21:00）
#   lookback 512，pred_len 5（逐 horizon 评估），确定性解码（服务端默认 top_k=1）
#
# 用法：bash run_session_opens_batch.sh [起始品种序号] [结束品种序号]
set -uo pipefail

KIT_DIR="/data/work/github/Kronos/predict_kit"
PY="$HOME/miniconda3/envs/py313/bin/python"
OUT_ROOT="/data/work/kronos/kronos_results/session_opens"
LOG_DIR="/data/temp/srch_logs"
START_DATE="${START_DATE:-2026-08-01}"
END_DATE="${END_DATE:-2026-11-27 23:00}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"
cd "$KIT_DIR" || exit 1

# 派生可用品种清单（能取到该区间数据的品种）；只取最后一行纯代码输出
PRODUCTS=$("$PY" - <<'EOF' 2>/dev/null | tail -1
import glob, os, sys
sys.path.insert(0, '/data/work/github/Kronos/predict_kit')
from kronos_kit.data import load_bars
codes = []
for p in sorted(glob.glob('/data/work/codeup/FuturesData/em_data/continuous/*_60s.csv')):
    prod = os.path.basename(p).split('_60s.csv')[0].rsplit('_', 1)[1]
    try:
        load_bars(prod, start='2026-08-01', end='2026-08-10')
        codes.append(prod.lower())
    except Exception:
        pass
print(' '.join(sorted(set(codes))))
EOF
)

read -r -a CODES <<< "$PRODUCTS"
TOTAL=${#CODES[@]}
echo "[$(date '+%F %T')] 品种数: $TOTAL"
echo "清单: ${CODES[*]}"

FROM=${1:-0}
TO=${2:-$TOTAL}
IDX=0

for c in "${CODES[@]}"; do
  IDX=$((IDX+1))
  if [ "$IDX" -le "$FROM" ] || [ "$IDX" -gt "$TO" ]; then continue; fi

  existing=$(ls "$OUT_ROOT"/${c}_*_sessionopens.parquet 2>/dev/null | head -1)
  if [ -n "$existing" ]; then
    echo "[$(date '+%F %T')] [$IDX/$TOTAL] $c 已有结果，跳过"
    continue
  fi

  echo "[$(date '+%F %T')] [$IDX/$TOTAL] ===== START $c ====="
  "$PY" predict_runner.py --contract "$c" --start "$START_DATE" --end "$END_DATE" \
      --session-opens --tag sessionopens --out-dir "$OUT_ROOT" \
      >> "$LOG_DIR/kronos_session_opens.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [$IDX/$TOTAL] [FAIL] $c rc=$rc"
    continue
  fi

  pred_file=$(ls "$OUT_ROOT"/${c}_*_sessionopens.parquet | tail -1)
  "$PY" evaluate_runner.py --pred "$pred_file" --by-session --by-horizon \
      --out-dir "$OUT_ROOT/eval" >> "$LOG_DIR/kronos_session_opens.log" 2>&1
  echo "[$(date '+%F %T')] [$IDX/$TOTAL] [DONE] $c -> $(basename "$pred_file")"
done

echo "[$(date '+%F %T')] ALL DONE (range $FROM..$TO of $TOTAL)"
