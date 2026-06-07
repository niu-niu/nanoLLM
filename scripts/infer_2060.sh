#!/bin/bash
# ============================================================
# nanoLLM — 推理启动脚本（RTX 2060 6GB）
# ============================================================
# 用法:
#   bash scripts/infer_2060.sh              # 交互式对话
#   bash scripts/infer_2060.sh --prompt "你好"  # 单次生成
#   bash scripts/infer_2060.sh --benchmark  # 测速
# ============================================================

set -e
cd "$(dirname "$0")/.."

if [ "$1" = "--benchmark" ]; then
    echo "📊 推理基准测试（RTX 2060）"
    python inference.py \
        --checkpoint checkpoints/final.pt \
        --device cuda \
        --mode benchmark

elif [ "$1" = "--prompt" ]; then
    echo "🎯 单次生成"
    python inference.py \
        --checkpoint checkpoints/final.pt \
        --device cuda \
        --mode single \
        --prompt "$2" \
        --max-new-tokens 256

elif [ "$1" = "--quantize" ]; then
    echo "🔧 导出 GGUF + 量化"
    python inference.py \
        --checkpoint checkpoints/final.pt \
        --mode export-gguf \
        --gguf-path models/nanollm-108m.gguf
    echo ""
    echo "在 RTX 2060 上用 llama.cpp 运行 GGUF:"
    echo "  llama-cli -m models/nanollm-108m.gguf -p \"你好\" -n 128"

else
    echo "💬 交互式对话模式"
    echo "   硬件: RTX 2060 6GB"
    echo "   模型: nanoLLM-108M"
    echo ""

    python inference.py \
        --checkpoint checkpoints/final.pt \
        --device cuda \
        --mode interactive
fi
