
# 使用官方 PyTorch CUDA Runtime 镜像
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    git \
    git-lfs \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 升级 pip
RUN pip install --no-cache-dir --upgrade pip

# 先复制依赖文件
COPY requirements.txt .

# 安装项目依赖，但保留基础镜像自带的 CUDA 版 PyTorch
RUN grep -v '^[[:space:]]*torch' requirements.txt \
    > /tmp/requirements-no-torch.txt \
    && pip install --no-cache-dir -r /tmp/requirements-no-torch.txt

# 复制项目代码
COPY . .

# Hugging Face 模型缓存
ENV HF_HOME=/root/.cache/huggingface
ENV PYTHONUNBUFFERED=1

# 默认进入 Bash，方便执行不同的项目脚本
CMD ["uvicorn", "kronos_server:app", "--host", "0.0.0.0", "--port", "8000"]
