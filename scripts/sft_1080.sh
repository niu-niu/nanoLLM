#!/bin/bash
# ============================================================
# nanoLLM — SFT 监督微调启动脚本（GTX 1080 8GB）
# ============================================================
# 用法:
#   bash scripts/sft_1080.sh full        # 完整流程（下载数据+训练）
#   bash scripts/sft_1080.sh data        # 只下载数据
#   bash scripts/sft_1080.sh train       # 只训练（数据已下载）
#   bash scripts/sft_1080.sh test        # 测试模型
#   bash scripts/sft_1080.sh export      # 导出合并权重
# ============================================================

set -e
cd "$(dirname "$0")/.."

MODE="${1:-full}"
BASE_MODEL="${2:-Qwen/Qwen2.5-0.5B-Instruct}"

case "$MODE" in
    full)
        echo "========================================"
        echo "nanoLLM SFT 微调（完整流程）"
        echo "基础模型: $BASE_MODEL"
        echo "硬件: GTX 1080 8GB"
        echo "预计时间: 6-12 小时"
        echo "========================================"
        echo ""
        echo "步骤 1/3: 下载训练数据..."
        python sft_train.py --mode download-data --output-dir data/sft
        echo ""
        echo "步骤 2/3: QLoRA 训练..."
        python sft_train.py \
            --mode full \
            --base-model "$BASE_MODEL" \
            --data-path data/sft/sft_data.jsonl \
            --output-dir checkpoints/sft \
            --batch-size 4 \
            --micro-batch-size 1 \
            --lr 2e-4 \
            --epochs 3 \
            --lora-r 16 \
            --max-seq-len 1024
        echo ""
        echo "步骤 3/3: 测试模型..."
        python sft_train.py --mode test --lora-path checkpoints/sft/final
        ;;

    data)
        echo "下载 SFT 数据..."
        python sft_train.py --mode download-data --output-dir data/sft
        ;;

    train)
        echo "QLoRA 训练..."
        python sft_train.py \
            --mode full \
            --base-model "$BASE_MODEL" \
            --data-path data/sft/sft_data.jsonl \
            --output-dir checkpoints/sft \
            --batch-size 4 \
            --micro-batch-size 1 \
            --lr 2e-4 \
            --epochs 3 \
            --lora-r 16 \
            --max-seq-len 1024
        ;;

    quick)
        echo "快速验证（小模型+少量数据）..."
        python sft_train.py \
            --mode full \
            --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
            --data-path hf:databricks/databricks-dolly-15k \
            --output-dir checkpoints/sft_quick \
            --batch-size 4 \
            --micro-batch-size 2 \
            --lr 5e-5 \
            --epochs 1 \
            --max-samples 500
        ;;

    test)
        echo "测试模型..."
        python sft_train.py \
            --mode test \
            --lora-path checkpoints/sft/final \
            --prompt "${2:-你是谁？请自我介绍一下。}"
        ;;

    export)
        echo "合并 LoRA 权重..."
        python sft_train.py \
            --mode export \
            --lora-path checkpoints/sft/final \
            --output-dir checkpoints/sft
        echo "合并完成: checkpoints/sft/merged"
        ;;

    *)
        echo "用法: bash scripts/sft_1080.sh [full|data|train|test|export|quick]"
        ;;
esac
