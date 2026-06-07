#!/bin/bash
# ============================================================
# nanoLLM — Docker 启动/管理脚本
# ============================================================
# 在 GTX 1080 / RTX 2060 机器上运行
# ============================================================

set -e
cd "$(dirname "$0")/.."

ACTION="${1:-help}"

case "$ACTION" in
    build)
        echo "🔨 构建 Docker 镜像..."
        docker compose build
        ;;

    start)
        echo "🚀 启动容器..."
        docker compose up -d
        echo "容器已启动。执行:"
        echo "  docker compose exec nanollm bash scripts/sft_1080.sh full"
        ;;

    stop)
        echo "🛑 停止容器..."
        docker compose down
        ;;

    shell)
        echo "💻 进入容器..."
        docker compose exec nanollm /bin/bash
        ;;

    sft)
        echo "🏋️ 开始 SFT 训练..."
        docker compose exec nanollm bash scripts/sft_1080.sh full
        ;;

    orpo)
        echo "🎯 开始 ORPO 对齐..."
        docker compose exec nanollm bash scripts/orpo_1080.sh sft
        ;;

    chat)
        echo "💬 交互式对话..."
        MODEL="${2:-checkpoints/sft/final}"
        docker compose exec nanollm python inference.py \
            --checkpoint "$MODEL" \
            --mode interactive
        ;;

    logs)
        echo "📜 训练日志..."
        docker compose logs -f
        ;;

    gpu)
        echo "🖥️  GPU 状态..."
        docker compose exec nanollm nvidia-smi
        ;;

    *)
        echo "========================================"
        echo "nanoLLM Docker 管理脚本"
        echo "========================================"
        echo "用法: bash scripts/docker_run.sh <action>"
        echo ""
        echo "动作:"
        echo "  build    — 构建镜像"
        echo "  start    — 启动容器"
        echo "  stop     — 停止容器"
        echo "  shell    — 进入容器终端"
        echo "  sft      — 执行 SFT 训练"
        echo "  orpo     — 执行 ORPO 对齐"
        echo "  chat     — 交互式对话"
        echo "  gpu      — 查看 GPU 状态"
        echo "  logs     — 查看日志"
        echo ""
        echo "完整流水线:"
        echo "  bash scripts/docker_run.sh build"
        echo "  bash scripts/docker_run.sh start"
        echo "  bash scripts/docker_run.sh sft    # 6-12h"
        echo "  bash scripts/docker_run.sh orpo   # 2-3h"
        echo "  bash scripts/docker_run.sh chat   # 测试"
        echo "  bash scripts/docker_run.sh stop"
        ;;
esac
