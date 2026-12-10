import os
import json
import threading
import traceback
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
import torch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from huggingface_hub import hf_hub_download

from model import Kronos, KronosTokenizer, KronosPredictor


# ============================================================
# 模型配置
# ============================================================

TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-base"
TOKENIZER_REVISION = "0e0117387f39004a9016484a186a908917e22426"

MODEL_REPO = "NeoQuasar/Kronos-base"
MODEL_REVISION = None

PRICE_COLS = ["open", "high", "low", "close", "volume", "amount"]

MAX_CONTEXT = int(os.getenv("KRONOS_MAX_CONTEXT", "2048"))

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

predictor = None
model_lock = threading.Lock()


# ============================================================
# 加载模型
# ============================================================

def load_kronos(max_context=2048):
    print("=" * 60)
    print("Loading Kronos-base")
    print("=" * 60)

    print("Loading Tokenizer config...")

    tokenizer_config_path = hf_hub_download(
        repo_id=TOKENIZER_REPO,
        filename="config.json",
        revision=TOKENIZER_REVISION
    )

    with open(tokenizer_config_path, "r", encoding="utf-8") as f:
        tokenizer_config = json.load(f)

    print("Loading Kronos Tokenizer...")

    tokenizer = KronosTokenizer.from_pretrained(
        TOKENIZER_REPO,
        revision=TOKENIZER_REVISION,
        **tokenizer_config
    )

    print("Loading Model config...")

    model_config_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="config.json",
        revision=MODEL_REVISION
    )

    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    print("Loading Kronos-base...")

    model = Kronos.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        **model_config
    )

    model = model.to(DEVICE)
    tokenizer = tokenizer.to(DEVICE)

    model.eval()

    result = KronosPredictor(
        model,
        tokenizer,
        device=DEVICE,
        max_context=max_context
    )

    print("=" * 60)
    print("Kronos-base loaded successfully")
    print("Device:", DEVICE)
    print("Max context:", max_context)

    if torch.cuda.is_available():
        print(
            "GPU allocated:",
            round(torch.cuda.memory_allocated() / 1024**2, 2),
            "MB"
        )

    print("=" * 60)

    return result


# ============================================================
# FastAPI 生命周期
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor

    # 服务启动时只加载一次模型
    predictor = load_kronos(MAX_CONTEXT)

    yield

    # 服务关闭时释放模型
    predictor = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Kronos server stopped")


app = FastAPI(
    title="Kronos Prediction API",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# 请求数据结构
# ============================================================

# 默认解码参数（可由请求覆盖）
DEFAULT_TEMPERATURE = float(os.getenv("KRONOS_TEMPERATURE", "0.7"))
DEFAULT_TOP_K = int(os.getenv("KRONOS_TOP_K", "1"))       # 1=贪心解码，结果确定
DEFAULT_TOP_P = float(os.getenv("KRONOS_TOP_P", "0.9"))
DEFAULT_SAMPLE_COUNT = int(os.getenv("KRONOS_SAMPLE_COUNT", "1"))
MAX_SAMPLE_COUNT = 16

# 单次 /predict_batch 允许的最大窗口数（2GB 卡实测 batch=32 是上限，留出余量默认 8）
MAX_BATCH = int(os.getenv("KRONOS_MAX_BATCH", "8"))


class PredictRequest(BaseModel):

    history: list[dict]

    pred_len: int = Field(default=5, ge=1, le=100)

    interval: int = Field(default=1, ge=1)

    lookback: int = Field(default=512, ge=10)

    # 历史评估时可以直接传入真实未来时间戳
    future_timestamps: Optional[list[str]] = None

    # ---- 解码参数 ----
    # temperature: 缩放 logits；top_k=1 时 argmax 不受温度影响
    temperature: float = Field(default=DEFAULT_TEMPERATURE, gt=0.0, le=5.0)

    # top_k: 0=关闭；1=贪心（确定性）；>1=前 k 个里随机
    top_k: int = Field(default=DEFAULT_TOP_K, ge=0, le=1024)

    # top_p: 核采样阈值；1.0=关闭；仅在 top_k=0 时生效
    top_p: float = Field(default=DEFAULT_TOP_P, gt=0.0, le=1.0)

    # sample_count: 并行采样路径数，最后取均值
    sample_count: int = Field(default=DEFAULT_SAMPLE_COUNT, ge=1, le=MAX_SAMPLE_COUNT)

    # seed: 固定随机种子（仅在有随机抽样时起作用）
    seed: Optional[int] = Field(default=None)


class BatchItem(BaseModel):
    """一个预测窗口。两种传法二选一：
    * history: 逐行 dict 列表（兼容格式）
    * history_columns: 列式 dict，{eob:[...], open:[...], ...}（快得多）
    """

    history: Optional[list[dict]] = None

    history_columns: Optional[dict] = None

    # 给出则按真实未来时间戳输出；不给则按 interval 递推
    future_timestamps: Optional[list[str]] = None


class PredictBatchRequest(BaseModel):
    """批量预测：同一请求内所有窗口共用 lookback / pred_len / 解码参数。"""

    items: list[BatchItem]

    pred_len: int = Field(default=5, ge=1, le=100)

    interval: int = Field(default=1, ge=1)

    lookback: int = Field(default=512, ge=10)

    temperature: float = Field(default=DEFAULT_TEMPERATURE, gt=0.0, le=5.0)

    top_k: int = Field(default=DEFAULT_TOP_K, ge=0, le=1024)

    top_p: float = Field(default=DEFAULT_TOP_P, gt=0.0, le=1.0)

    sample_count: int = Field(default=DEFAULT_SAMPLE_COUNT, ge=1, le=MAX_SAMPLE_COUNT)

    seed: Optional[int] = Field(default=None)


def _history_to_frame(history: list[dict], lookback: int) -> pd.DataFrame:
    """逐行 dict 格式的 history -> DataFrame。"""
    if len(history) < lookback:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient history: received {len(history)}, required {lookback}",
        )

    frame = pd.DataFrame(history)

    required_cols = ["eob"] + PRICE_COLS
    missing_cols = [c for c in required_cols if c not in frame.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing_cols}")

    frame = frame.tail(lookback).copy()
    frame["eob"] = pd.to_datetime(frame["eob"], utc=True, errors="coerce").dt.tz_convert("Asia/Shanghai")
    if frame["eob"].isna().any():
        raise HTTPException(status_code=400, detail="Invalid history timestamps")

    for col in PRICE_COLS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[PRICE_COLS].isna().any().any():
        raise HTTPException(status_code=400, detail="Invalid numeric values in history")

    return frame.sort_values("eob").reset_index(drop=True)


def _item_to_frame(item: "BatchItem", lookback: int) -> pd.DataFrame:
    """根据传入格式（逐行/列式）构造 DataFrame。"""
    if item.history_columns is not None:
        return _columns_to_frame(item.history_columns, lookback)
    if item.history is not None:
        return _history_to_frame(item.history, lookback)
    raise HTTPException(
        status_code=400, detail="Each item needs history or history_columns"
    )


def _columns_to_frame(columns: dict, lookback: int) -> pd.DataFrame:
    """列式 payload -> DataFrame（直接造，不走逐行）。"""
    required_cols = ["eob"] + PRICE_COLS
    missing = [c for c in required_cols if c not in columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

    lengths = {len(columns[c]) for c in required_cols}
    if len(lengths) != 1:
        raise HTTPException(status_code=400, detail=f"Column length mismatch: {sorted(lengths)}")

    if lengths.pop() < lookback:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient history: received {len(columns['eob'])}, required {lookback}",
        )

    frame = pd.DataFrame({c: columns[c][-lookback:] for c in required_cols})
    frame["eob"] = pd.to_datetime(frame["eob"], utc=True, errors="coerce").dt.tz_convert("Asia/Shanghai")
    if frame["eob"].isna().any():
        raise HTTPException(status_code=400, detail="Invalid history timestamps")

    for col in PRICE_COLS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[PRICE_COLS].isna().any().any():
        raise HTTPException(status_code=400, detail="Invalid numeric values in history")

    return frame.sort_values("eob").reset_index(drop=True)
    """把请求里的 history 转成 (价格 DataFrame, 带 eob 的 DataFrame)。共用校验逻辑。"""
    if len(history) < lookback:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient history: received {len(history)}, required {lookback}",
        )

    frame = pd.DataFrame(history).tail(lookback).copy()

    required_cols = ["eob"] + PRICE_COLS
    missing_cols = [c for c in required_cols if c not in frame.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing_cols}")

    frame["eob"] = pd.to_datetime(frame["eob"], utc=True, errors="coerce").dt.tz_convert("Asia/Shanghai")
    if frame["eob"].isna().any():
        raise HTTPException(status_code=400, detail="Invalid history timestamps")

    for col in PRICE_COLS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[PRICE_COLS].isna().any().any():
        raise HTTPException(status_code=400, detail="Invalid numeric values in history")

    return frame.sort_values("eob").reset_index(drop=True), frame


def _build_y_timestamp(
    history: pd.DataFrame, future_timestamps: Optional[list[str]], pred_len: int, interval: int
) -> pd.Series:
    """构造未来时间戳（真实时间戳优先，否则按 interval 递推）。"""
    if future_timestamps is not None:
        if len(future_timestamps) != pred_len:
            raise HTTPException(
                status_code=400, detail="future_timestamps length must equal pred_len"
            )
        series = pd.Series(
            pd.to_datetime(future_timestamps, utc=True, errors="coerce")
        ).dt.tz_convert("Asia/Shanghai")
        if series.isna().any():
            raise HTTPException(status_code=400, detail="Invalid future timestamps")
        return series

    last_timestamp = history["eob"].iloc[-1]
    return pd.Series(
        pd.date_range(
            start=last_timestamp + pd.Timedelta(minutes=interval),
            periods=pred_len,
            freq=f"{interval}min",
        )
    )


def _frame_to_predictions(result: pd.DataFrame) -> list[dict]:
    """预测结果 DataFrame -> 可 JSON 序列化的行列表。"""
    items = []
    for timestamp, row in result.iterrows():
        item = {"eob": pd.Timestamp(timestamp).isoformat()}
        for col in PRICE_COLS:
            item[col] = float(row[col])
        items.append(item)
    return items


# ============================================================
# 健康检查
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok" if predictor is not None else "loading",
        "model": MODEL_REPO,
        "device": DEVICE
    }


# ============================================================
# 模型信息
# ============================================================

@app.get("/info")
def info():

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    gpu_memory = None

    if torch.cuda.is_available():
        gpu_memory = {
            "allocated_mb": round(
                torch.cuda.memory_allocated() / 1024**2, 2
            ),
            "reserved_mb": round(
                torch.cuda.memory_reserved() / 1024**2, 2
            )
        }

    return {
        "model": MODEL_REPO,
        "tokenizer": TOKENIZER_REPO,
        "device": DEVICE,
        "max_context": MAX_CONTEXT,
        "max_batch": MAX_BATCH,
        "decoding_defaults": {
            "temperature": DEFAULT_TEMPERATURE,
            "top_k": DEFAULT_TOP_K,
            "top_p": DEFAULT_TOP_P,
            "sample_count": DEFAULT_SAMPLE_COUNT,
            "max_sample_count": MAX_SAMPLE_COUNT,
            "note": "top_k=1 为贪心解码，结果确定且 temperature/top_p 不生效",
        },
        "gpu_memory": gpu_memory
    }


# ============================================================
# 预测接口
# ============================================================

@app.post("/predict")
def predict(request: PredictRequest):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    if request.lookback > MAX_CONTEXT:
        raise HTTPException(
            status_code=400,
            detail=f"lookback cannot exceed {MAX_CONTEXT}"
        )

    if len(request.history) < request.lookback:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Insufficient history: "
                f"received {len(request.history)}, "
                f"required {request.lookback}"
            )
        )

    try:
        # 只使用最近 lookback 条历史数据
        history = pd.DataFrame(request.history)
        history = history.tail(request.lookback).copy()

        required_cols = ["eob"] + PRICE_COLS

        missing_cols = [
            col for col in required_cols
            if col not in history.columns
        ]

        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing_cols}"
            )

        # 时间戳统一转换为上海时区
        history["eob"] = pd.to_datetime(
            history["eob"],
            utc=True,
            errors="coerce"
        ).dt.tz_convert("Asia/Shanghai")

        if history["eob"].isna().any():
            raise HTTPException(
                status_code=400,
                detail="Invalid history timestamps"
            )

        # 数值列转换
        for col in PRICE_COLS:
            history[col] = pd.to_numeric(
                history[col],
                errors="coerce"
            )

        if history[PRICE_COLS].isna().any().any():
            raise HTTPException(
                status_code=400,
                detail="Invalid numeric values in history"
            )

        history = history.sort_values("eob").reset_index(drop=True)

        x_df = history[PRICE_COLS].copy()

        # 必须使用 pandas Series，供 Kronos 内部 .dt 访问
        x_timestamp = pd.Series(history["eob"])

        # 未来时间戳
        if request.future_timestamps is not None:

            if len(request.future_timestamps) != request.pred_len:
                raise HTTPException(
                    status_code=400,
                    detail="future_timestamps length must equal pred_len"
                )

            y_timestamp = pd.Series(
                pd.to_datetime(
                    request.future_timestamps,
                    utc=True,
                    errors="coerce"
                )
            ).dt.tz_convert("Asia/Shanghai")

            if y_timestamp.isna().any():
                raise HTTPException(
                    status_code=400,
                    detail="Invalid future timestamps"
                )

        else:

            last_timestamp = history["eob"].iloc[-1]

            y_timestamp = pd.Series(
                pd.date_range(
                    start=last_timestamp
                    + pd.Timedelta(minutes=request.interval),
                    periods=request.pred_len,
                    freq=f"{request.interval}min"
                )
            )

        # GPU 推理串行执行
        with model_lock:
            old_max_context = predictor.max_context
            predictor.max_context = request.lookback

            # 固定随机种子（仅对随机抽样生效；top_k=1 时本来就不随机）
            if request.seed is not None:
                torch.manual_seed(int(request.seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(request.seed))

            try:

                with torch.inference_mode():

                    result = predictor.predict(
                        df=x_df,
                        x_timestamp=x_timestamp,
                        y_timestamp=y_timestamp,
                        pred_len=request.pred_len,
                        T=request.temperature,
                        top_k=request.top_k,
                        top_p=request.top_p,
                        sample_count=request.sample_count,
                        verbose=False
                    )
            finally:
                # 恢复原始配置
                predictor.max_context = old_max_context
        # 转换为 JSON 可序列化结构
        predictions = []

        for timestamp, row in result.iterrows():

            item = {
                "eob": pd.Timestamp(timestamp).isoformat()
            }

            for col in PRICE_COLS:
                value = row[col]
                item[col] = float(value)

            predictions.append(item)

        return {
            "success": True,
            "model": MODEL_REPO,
            "device": DEVICE,
            "pred_len": request.pred_len,
            "lookback": request.lookback,
            "decoding": {
                "temperature": request.temperature,
                "top_k": request.top_k,
                "top_p": request.top_p,
                "sample_count": request.sample_count,
                "seed": request.seed,
                "deterministic": request.top_k == 1,
            },
            "predictions": predictions
        }

    except HTTPException:
        raise

    except Exception as e:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# 批量预测接口
# ============================================================

@app.post("/predict_batch")
def predict_batch(request: PredictBatchRequest):

    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not ready")

    n_items = len(request.items)
    if n_items == 0:
        raise HTTPException(status_code=400, detail="items cannot be empty")

    if n_items > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=(
                f"batch too large: {n_items} > MAX_BATCH({MAX_BATCH})。"
                "显存有限，请调大环境变量 KRONOS_MAX_BATCH 前先实测"
            ),
        )

    if request.lookback > MAX_CONTEXT:
        raise HTTPException(
            status_code=400, detail=f"lookback cannot exceed {MAX_CONTEXT}"
        )

    try:
        df_list, x_list, y_list = [], [], []

        for idx, item in enumerate(request.items):
            history = _item_to_frame(item, request.lookback)

            if history["eob"].duplicated().any():
                raise HTTPException(
                    status_code=400, detail=f"duplicated eob in item {idx}"
                )

            x_df = history[PRICE_COLS].copy()
            x_timestamp = pd.Series(history["eob"])
            y_timestamp = _build_y_timestamp(
                history, item.future_timestamps, request.pred_len, request.interval
            )

            df_list.append(x_df.reset_index(drop=True))
            x_list.append(x_timestamp.reset_index(drop=True))
            y_list.append(y_timestamp.reset_index(drop=True))

        with model_lock:
            old_max_context = predictor.max_context
            predictor.max_context = request.lookback

            if request.seed is not None:
                torch.manual_seed(int(request.seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(request.seed))

            try:
                with torch.inference_mode():
                    results = predictor.predict_batch(
                        df_list=df_list,
                        x_timestamp_list=x_list,
                        y_timestamp_list=y_list,
                        pred_len=request.pred_len,
                        T=request.temperature,
                        top_k=request.top_k,
                        top_p=request.top_p,
                        sample_count=request.sample_count,
                        verbose=False,
                    )
            finally:
                predictor.max_context = old_max_context

        if len(results) != n_items:
            raise RuntimeError(
                f"Unexpected batch result count: {len(results)} != {n_items}"
            )

        return {
            "success": True,
            "model": MODEL_REPO,
            "device": DEVICE,
            "n_items": n_items,
            "pred_len": request.pred_len,
            "lookback": request.lookback,
            "decoding": {
                "temperature": request.temperature,
                "top_k": request.top_k,
                "top_p": request.top_p,
                "sample_count": request.sample_count,
                "seed": request.seed,
                "deterministic": request.top_k == 1,
            },
            "results": [
                {"predictions": _frame_to_predictions(res)} for res in results
            ],
        }

    except HTTPException:
        raise

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
