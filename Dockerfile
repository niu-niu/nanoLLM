# ============================================================
# nanoLLM — Docker 训练环境
# ============================================================
# 构建:
#   docker build -t nanollm .
#
# 运行训练:
#   docker run --gpus all -v $(pwd):/workspace nanollm \
#     python sft_train.py --mode full
#
# 运行交互式:
#   docker run -it --gpus all -v $(pwd):/workspace nanollm /bin/bash
#
# 运行推理:
#   docker run --gpus all -v $(pwd):/workspace nanollm \
#     python inference.py --checkpoint checkpoints/sft/final --mode interactive
# ============================================================

# ── 基础镜像：CUDA 12.1 + cuDNN + Ubuntu 22.04 ──
# 选择与 GTX 1080 (Compute Capability 6.1) 兼容的最新 CUDA
# GTX 1080 支持 CUDA 12.x（最大化兼容性取 12.1）
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# ── 环境变量 ──
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV TORCH_CUDA_ARCH_LIST="6.1;7.5"  # GTX 1080 (6.1) + RTX 2060 (7.5)

# ── 系统依赖 ──
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    wget \
    curl \
    vim \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

# ── 工作目录 ──
WORKDIR /workspace

# ── 安装 Python 依赖 ──
# 分层安装：常用依赖放前面，利用 Docker 缓存
RUN pip install --upgrade pip

# 核心 ML 框架
RUN pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# Transformers 生态
RUN pip install \
    transformers>=4.36.0 \
    datasets>=2.14.0 \
    tokenizers>=0.15.0 \
    accelerate>=0.25.0

# 微调工具
RUN pip install \
    peft>=0.7.0 \
    trl>=0.8.0 \
    bitsandbytes>=0.41.0

# 数据处理和日志
RUN pip install \
    numpy>=1.22 \
    tqdm>=4.60 \
    tensorboard>=2.14.0 \
    pyyaml>=6.0

# 推理工具
RUN pip install \
    sentencepiece \
    protobuf

# ── 默认命令 ──
CMD ["python", "--version"]
