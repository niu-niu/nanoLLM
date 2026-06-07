#!/bin/bash
# ============================================================
# nanoLLM — CPU 推理（llama.cpp GGUF）
# ============================================================
# 在任何有 llama.cpp 的机器上运行
# ============================================================

echo "🧠 nanoLLM CPU 推理"
echo ""
echo "前提: 安装 llama.cpp"
echo "  brew install llama.cpp          # macOS"
echo "  git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make"
echo ""

MODEL="models/nanollm-108m.gguf"

if [ ! -f "$MODEL" ]; then
    echo "❌ 未找到 GGUF 模型: $MODEL"
    echo "   先运行: bash scripts/infer_2060.sh --quantize"
    exit 1
fi

echo "启动推理（CPU, GGUF Q4_K_M 量化）..."
llama-cli \
    -m "$MODEL" \
    -p "$1" \
    -n 256 \
    -t 4 \
    -ngl 0 \
    --temp 0.7
