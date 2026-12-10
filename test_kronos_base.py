
import json
import time
import torch

from huggingface_hub import hf_hub_download
from model import Kronos, KronosTokenizer, KronosPredictor


TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-base"
TOKENIZER_REVISION = "0e0117387f39004a9016484a186a908917e22426"

MODEL_REPO = "NeoQuasar/Kronos-base"


def load_config(repo, revision=None):

    path = hf_hub_download(
        repo_id=repo,
        filename="config.json",
        revision=revision
    )

    with open(path, "r") as f:
        return json.load(f)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = "cuda:0"

    print("=" * 55)
    print("KRONOS-BASE GPU TEST")
    print("=" * 55)

    print(torch.cuda.get_device_name(0))

    # 清理显存统计
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 1. 加载 Tokenizer
    print("\n[1] Loading tokenizer...")

    tokenizer_config = load_config(
        TOKENIZER_REPO,
        TOKENIZER_REVISION
    )

    tokenizer = KronosTokenizer.from_pretrained(
        TOKENIZER_REPO,
        revision=TOKENIZER_REVISION,
        **tokenizer_config
    ).to(device)

    # 2. 加载 Kronos-base
    print("\n[2] Loading Kronos-base...")

    model_config = load_config(MODEL_REPO)

    print("Model config:", model_config)

    model = Kronos.from_pretrained(
        MODEL_REPO,
        **model_config
    ).to(device)

    model.eval()
    tokenizer.eval()

    print("Model parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    print(
        "GPU allocated after loading:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

    # 3. 初始化 Predictor
    print("\n[3] Initializing predictor...")

    predictor = KronosPredictor(
        model,
        tokenizer,
        device=device,
        max_context=512
    )

    # 4. 读取与之前相同的真实行情
    print("\n[4] Loading futures data...")

    import pandas as pd

    csv_path = "/data/futures/continuous/SHFE_ZN_60s.csv"

    df = pd.read_csv(csv_path)

    df = df[df["symbol"] == "SHFE.ZN"].copy()

    df["eob"] = pd.to_datetime(
        df["eob"],
        utc=True
    ).dt.tz_convert("Asia/Shanghai")

    df = df.sort_values("eob")
    df = df.drop_duplicates("eob", keep="last")

    cols = [
        "open", "high", "low", "close",
        "volume", "amount"
    ]

    for col in cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(subset=cols)

    x_df = df[cols].iloc[-512:].reset_index(drop=True)
    x_timestamp = df["eob"].iloc[-512:].reset_index(drop=True)

    last_time = x_timestamp.iloc[-1]

    y_timestamp = pd.Series([
        last_time + pd.Timedelta(minutes=i)
        for i in range(1, 6)
    ])

    # 5. GPU 预测
    print("\n[5] Running prediction...")

    torch.cuda.reset_peak_memory_stats()

    start = time.time()

    with torch.inference_mode():

        result = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=5,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=1,
            verbose=True
        )

    torch.cuda.synchronize()

    elapsed = time.time() - start

    print("\nPrediction result:")
    print(result)

    print("\n========== GPU MEMORY ==========")

    print(
        "Allocated:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

    print(
        "Reserved:",
        round(torch.cuda.memory_reserved() / 1024**2, 2),
        "MB"
    )

    print(
        "Peak allocated:",
        round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "MB"
    )

    print(
        "Peak reserved:",
        round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        "MB"
    )

    print("Prediction time:", round(elapsed, 3), "seconds")

    print("\nKRONOS-BASE TEST SUCCESS")


if __name__ == "__main__":
    main()
