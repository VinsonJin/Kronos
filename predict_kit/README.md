# kronos 预测工具箱

拆自 `Kronos` 仓库里的 `predict_futures.py`（那个脚本把「批量遍历 77 个 CSV + 预测 + 评估」全塞在一起，不可控）。现在按职责拆成三个互不依赖的部分，**一次只处理一个品种 + 一个时间区间**。

```
Kronos/predict_kit/                 # python 代码（随仓库走）
├── kronos_kit/
│   ├── client.py          # 只做 HTTP：调服务、解析返回（不读文件、不落盘）
│   ├── data.py            # 只读行情：按品种 + 起止时间取连续合约 K 线
│   └── __init__.py
├── predict_runner.py      # 只做预测：调 client + 落盘 parquet + manifest
├── evaluate_runner.py     # 只做评估：读 parquet + 对齐真实价 + 出指标
└── README.md              # 本文件

/data/work/kronos/                  # 结果（宿主目录，不入仓库）
└── kronos_results/
    ├── *.parquet / *.json    # 预测长表 + manifest
    └── eval/                 # 评估汇总表、逐 horizon 表、明细
```

## 环境

```bash
source /home/vinson/miniconda3/etc/profile.d/conda.sh && conda activate py313
```

依赖：`pandas / numpy / requests / pyarrow`（py313 环境已有）。

## 端口约定

| 运行位置 | `--api-url` |
|---|---|
| 宿主（默认） | `http://127.0.0.1:18000` |
| 容器内直连 | `http://127.0.0.1:8000` |

容器 `kronos` 把 8000 映射到宿主 127.0.0.1:18000。

## 一、预测：predict_runner.py

按品种 + 时间区间取数，对区间内每 `stride` 根 bar 取一个预测起点，调模型预测未来 `pred_len` 根，全部结果写成一张长表。

```bash
cd /data/work/github/Kronos/predict_kit

# 单点：只对区间最后一根预测
python predict_runner.py --contract zn --start "2026-11-20 09:00" \
    --end "2026-11-26 23:00" --max-origins 1

# 滚动：区间内每 60 根取一个起点，最多 50 个
python predict_runner.py --contract zn --start "2026-11-20 09:00" \
    --end "2026-11-26 23:00" --stride 60 --max-origins 50

# 只看计划不调模型
python predict_runner.py --contract zn --start "2026-11-25 09:00" --dry-run
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--contract` | 必填 | `zn` / `SHFE_ZN` / `SHFE.ZN` 均可 |
| `--start` / `--end` | 无 / 数据末根 | 取数区间（含端点） |
| `--lookback` | 512 | 历史窗口，**>512 直接报错**（Kronos-base 训练上下文） |
| `--pred-len` | 5 | 预测未来几根 |
| `--stride` | 1 | 每 N 根 bar 取一个起点 |
| `--max-origins` | 0（不限） | 最多几个起点；超了按等距抽样 |
| `--source` | csv | `csv`（永远最新）/ `pkl`（快但可能滞后） |

输出：

```
kronos_results/{code}_{首起点}_{末起点}_L{lookback}_P{pred_len}_S{stride}.parquet
kronos_results/同名 .json    # manifest：参数、模型、设备、起点数、失败数
```

parquet 是长表，一行 = 一个（起点 × horizon）：

```
contract  product  origin_eob  horizon  target_eob  base_close
pred_open pred_high pred_low pred_close pred_volume pred_amount
```

`base_close` 是预测起点时刻的历史最后价，评估方向准确率时作为基准，避免二次对齐。

## 二、评估：evaluate_runner.py

只读预测 parquet，按 `target_eob` 对齐真实 close，算指标。**不调用模型**。

```bash
cd /data/work/github/Kronos/predict_kit

python evaluate_runner.py --pred /data/work/kronos/kronos_results/zn_2026...parquet
python evaluate_runner.py --pred /data/work/kronos/kronos_results/          # 整个目录
python evaluate_runner.py --pred /data/work/kronos/kronos_results/ --by-horizon --min-move-bp 2
```

指标口径：

| 指标 | 含义 |
|---|---|
| `close_mae` / `close_rmse` / `close_mape_pct` | 价格误差 |
| `bias` | 平均 (pred − actual)，正 = 系统性高估 |
| `up_share_pct` | 实际上涨占比 —— **「永远看涨」的准确率**，参照线 |
| `dir_acc_pct` | 方向准确率，剔除预测恰好等于基准价的样本 |
| `dir_acc_sig_pct` | 只统计 \|实际涨跌\| ≥ `min_move_bp` 的样本 |
| `edge_vs_up_pct` | `dir_acc − up_share`，**真正要看的是这个** |

> 判读铁律：`dir_acc` 必须与 `up_share` 一起看。若 up_share=52%、dir_acc=52%，模型只是在押注上涨，没有增量信息。

输出：`kronos_results/eval/eval_summary_<contracts>.csv`、`eval_detail_<contracts>.parquet`，加 `--by-horizon` 再出逐 horizon 表。

> 评估产物写在 `eval/` 子目录，且文件名以 `eval_` 开头；目录模式扫描时会自动跳过它们，不会把评估表当成预测输入。

## 四、解码参数（服务端已暴露）

`POST /predict` 支持五个可选字段，不传则用服务端默认（`T=0.7`、`top_k=1`、`top_p=0.9`、`sample_count=1`、`seed=None`）：

| 字段 | 默认 | 作用 |
|---|---|---|
| `temperature` | 0.7 | 缩放 logits；**`top_k=1` 时完全无效**（argmax 不受温度影响） |
| `top_k` | 1 | 0=关闭；**1=贪心解码，结果确定**；>1=前 k 个里随机 |
| `top_p` | 0.9 | 核采样；仅在 `top_k=0` 时生效 |
| `sample_count` | 1 | 并行路径数，结果取均值；显存/耗时 ×N |
| `seed` | None | 固定随机种子；仅在有随机抽样时起作用 |

CLI 对应 `--temperature / --top-k / --top-p / --sample-count / --seed`，manifest 会记录（`null` = 用服务端默认）。

**实测基准（ZN，lookback 512，pred_len 5，GTX 750 Ti 2GB）**

| 配置 | 耗时 | 可重复 | 峰值 reserved |
|---|---|---|---|
| 默认 `top_k=1` | 1.25s | ✅ | 468 MiB |
| `top_k=0` | 1.11s | ❌ | 468 MiB |
| `top_k=0, seed=42` | 1.11s | ✅ | 468 MiB |
| `top_k=0, sample_count=5` | 3.08s | ❌（需配 seed） | 680 MiB |

> 同卡还有 ollama `llama-server` 常驻 472 MiB；n=5 时仍有约 371 MiB 余量，不要开到 n=8 以上。

## 五、与旧脚本的关系

`Kronos/predict_futures.py` 已由本目录取代，保留仅作历史参考。差别：

| 项 | 旧 predict_futures.py | 本工具 |
|---|---|---|
| 数据范围 | 一次 glob 全部 CSV × 全部 symbol | 单品种 + 起止时间 |
| 评估 | 内嵌在预测流程里，不可单独跑 | 独立进程，读 parquet |
| 预测起点 | 只能取数据尾部 | 任意区间 + 步长 + 上限 |
| 输出 | CSV，含评估混在一起 | parquet 长表 + manifest，评估独立成表 |
| 基准 | 无 | `up_share` 参照线 + `edge_vs_up` |

## 六、已知限制

1. 服务端仍允许 `lookback ≤ 2048`（`KRONOS_MAX_CONTEXT`）；**512 锁只在客户端**，直连 HTTP 仍可传大值。
2. GPU 是 GTX 750 Ti 2GB，服务端 `model_lock` 串行 → 不要在宿主开多进程并发打这个服务。
3. 逐 bar 全量评估不可行：77 品种合计 573 万 bar，按 1.1s/次约 **72 天**。用 `--stride` 控制。
