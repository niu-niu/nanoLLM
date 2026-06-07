#!/bin/bash
# ============================================================
# nanoLLM — 训练启动脚本（GTX 1080 8GB）
# ============================================================
# 用法:
#   bash scripts/train_108m.sh              # 训练 108M 模型
#   bash scripts/train_108m.sh --resume     # 断点续训
#   bash scripts/train_108m.sh --quick      # 快速验证（小数据小模型）
# ============================================================

set -e
cd "$(dirname "$0")/.."

QUICK=false
RESUME=""

for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=true ;;
        --resume) RESUME="--resume checkpoints/step_*.pt" ;;
    esac
done

if [ "$QUICK" = true ]; then
    echo "🚀 快速验证模式 — 26M 模型 + 少量数据"
    python train.py \
        --model 26m \
        --max-tokens 100000000 \
        --batch-size 4 \
        --lr 5e-4 \
        --dtype fp16
else
    echo "🚀 nanoLLM-108M 训练启动"
    echo "   硬件: GTX 1080 8GB"
    echo "   精度: fp16 + AMP"
    echo "   预计训练时间: 3-5 天"
    echo ""

    python train.py \
        $RESUME \
        --model 108m \
        --max-tokens 5000000000 \
        --batch-size 4 \
        --lr 4e-4 \
        --dtype fp16
fi
