#!/bin/bash
# ============================================================
# nanoLLM — ORPO 偏好对齐启动脚本（GTX 1080 8GB）
# ============================================================
# 用法:
#   bash scripts/orpo_1080.sh                    # 在 SFT 模型上做 ORPO
#   bash scripts/orpo_1080.sh raw                # 从原始模型做 ORPO
#   bash scripts/orpo_1080.sh quick              # 快速验证
# ============================================================

set -e
cd "$(dirname "$0")/.."

MODE="${1:-sft}"

case "$MODE" in
    sft)
        echo "========================================"
        echo "ORPO 偏好对齐（基于 SFT 模型）"
        echo "基础模型: checkpoints/sft/merged"
        echo "预计时间: 2-3 小时"
        echo "========================================"
        python orpo_train.py \
            --base-model checkpoints/sft/merged \
            --output-dir checkpoints/orpo \
            --batch-size 4 \
            --lr 1e-5 \
            --beta 0.1 \
            --epochs 1 \
            --max-samples 20000
        ;;

    raw)
        echo "========================================"
        echo "ORPO 偏好对齐（从原始模型，单阶段）"
        echo "基础模型: Qwen/Qwen2.5-0.5B-Instruct"
        echo "预计时间: 3-5 小时"
        echo "========================================"
        python orpo_train.py \
            --base-model Qwen/Qwen2.5-0.5B-Instruct \
            --output-dir checkpoints/orpo_raw \
            --batch-size 4 \
            --lr 2e-5 \
            --beta 0.1 \
            --epochs 1 \
            --max-samples 10000
        ;;

    quick)
        echo "快速验证..."
        python orpo_train.py \
            --base-model Qwen/Qwen2.5-0.5B-Instruct \
            --output-dir checkpoints/orpo_quick \
            --batch-size 4 \
            --lr 2e-5 \
            --beta 0.1 \
            --epochs 1 \
            --max-samples 500
        ;;

    *)
        echo "用法: bash scripts/orpo_1080.sh [sft|raw|quick]"
        ;;
esac
