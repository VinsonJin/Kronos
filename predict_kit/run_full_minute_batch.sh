#!/usr/bin/env bash
# 全品种「逐分钟全量」预测 + 评估（可按分片并行，按品种断点续跑）
#
# 口径（2026-12-10 老金确认）：
#   品种 = StrategySimulator 的 Tools/contract_config.py::_SLIPPAGE_MAP 全部品种
#   覆盖 = 2026-01-01 → 2026-04-30 每个可交易分钟一个预测起点（stride=1）
#   pred_len=5，逐 horizon 落盘；开盘时点打 session 标签，事后可单独统计
#   解码 = 服务端默认（top_k=1 贪心，可复现）
#
# 并行：用 SHARD / NF 把品种列表切成 NF 份，每份连不同的 API_URL。
# 用法：
#   SHARD=1 NF=2 API_URL=http://127.0.0.1:18000 bash run_full_minute_batch.sh
#   SHARD=2 NF=2 API_URL=http://127.0.0.1:18001 bash run_full_minute_batch.sh
set -uo pipefail

KIT_DIR="/data/work/github/Kronos/predict_kit"
PY="$HOME/miniconda3/envs/py313/bin/python"
OUT_ROOT="/data/work/kronos/kronos_results/full_minute"
LOG_DIR="/data/temp/srch_logs"
START_DATE="${START_DATE:-2026-01-01 00:00}"
END_DATE="${END_DATE:-2026-04-30 23:59}"
STRIDE="${STRIDE:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
SHARD="${SHARD:-1}"
NF="${NF:-1}"
API_URL="${API_URL:-http://127.0.0.1:18000}"
TAG="${TAG:-fullminute}"

mkdir -p "$OUT_ROOT" "$LOG_DIR"
cd "$KIT_DIR" || exit 1

# 品种清单 = _SLIPPAGE_MAP（唯一权威来源），并校验数据可取
PRODUCTS=$(PYTHONPATH=/data/work/github/StrategySimulator "$PY" - <<'EOF' 2>/dev/null | tail -1
import sys
sys.path.insert(0, '/data/work/github/StrategySimulator')
from Tools.contract_config import _SLIPPAGE_MAP
sys.path.insert(0, '/data/work/github/Kronos/predict_kit')
from kronos_kit.data import load_bars
codes = []
for c in sorted(_SLIPPAGE_MAP.keys()):
    try:
        load_bars(c, start='2026-01-05', end='2026-01-09')
        codes.append(c)
    except Exception:
        pass
print(' '.join(codes))
EOF
)

read -r -a ALL_CODES <<< "$PRODUCTS"
TOTAL=${#ALL_CODES[@]}

# 分片
CODES=()
for i in "${!ALL_CODES[@]}"; do
  if [ $(( (i + 1) % NF )) -eq $(( SHARD % NF )) ]; then
    CODES+=("${ALL_CODES[$i]}")
  fi
done
MINE=${#CODES[@]}

echo "[$(date '+%F %T')] 全库品种 $TOTAL，本分片 $SHARD/$NF 负责 $MINE 个"
echo "本片清单: ${CODES[*]}"
echo "API: $API_URL  区间: $START_DATE → $END_DATE  stride=$STRIDE"

IDX=0
for c in "${CODES[@]}"; do
  IDX=$((IDX+1))

  existing=$(ls "$OUT_ROOT"/${c}_*_${TAG}.parquet 2>/dev/null | head -1)
  if [ -n "$existing" ]; then
    echo "[$(date '+%F %T')] [$IDX/$MINE] $c 已有结果，跳过"
    continue
  fi

  echo "[$(date '+%F %T')] [$IDX/$MINE] ===== START $c ====="
  "$PY" predict_runner.py --contract "$c" --start "$START_DATE" --end "$END_DATE" \
      --stride "$STRIDE" --tag "$TAG" --out-dir "$OUT_ROOT" --api-url "$API_URL" \
      --batch-size "$BATCH_SIZE" --flush-every 2000 \
      >> "$LOG_DIR/kronos_full_minute_shard${SHARD}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date '+%F %T')] [$IDX/$MINE] [FAIL] $c rc=$rc"
    continue
  fi

  pred_file=$(ls "$OUT_ROOT"/${c}_*_${TAG}.parquet | tail -1)
  "$PY" evaluate_runner.py --pred "$pred_file" --by-session --by-horizon \
      --out-dir "$OUT_ROOT/eval" >> "$LOG_DIR/kronos_full_minute_shard${SHARD}.log" 2>&1
  echo "[$(date '+%F %T')] [$IDX/$MINE] [DONE] $c -> $(basename "$pred_file")"
done

echo "[$(date '+%F %T')] SHARD $SHARD/$NF ALL DONE"
