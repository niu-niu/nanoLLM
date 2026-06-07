# nanoLLM

在**单张旧 GPU**（GTX 1080 8GB / RTX 2060 6GB）上训练一个**真实可用的小语言模型**，一周内完成。

## 项目目标

| 属性 | 值 |
|:----|:----|
| **路线** | Track A: QLoRA 微调（快速）→ Track B: 从零训练（挑战） |
| **训练硬件** | GTX 1080 8GB / RTX 2060 6GB |
| **训练时间** | 微调: 6-12 小时 / 从零训练: 3-5 天 |
| **推理硬件** | RTX 2060（GPU）或 CPU（llama.cpp GGUF） |
| **模型可用性** | ✅ 基础对话 / ✅ 指令遵循 / ✅ 安全对齐 |

## 快速开始 — 微调一个可用的对话模型（6-12 小时）

这是**最快获得真实可用模型**的路径。

### 选项 A：Docker（推荐）

```bash
# 1. 在有 GTX 1080 的机器上克隆项目
git clone <repo> && cd nanoLLM

# 2. 构建 Docker 镜像
bash scripts/docker_run.sh build

# 3. 启动容器
bash scripts/docker_run.sh start

# 4. 开始 SFT 训练（自动下载数据 + 训练，6-12 小时）
bash scripts/docker_run.sh sft

# 5. 训练完成后，交互式测试
bash scripts/docker_run.sh chat

# 6.（可选）ORPO 对齐（2-3 小时）
bash scripts/docker_run.sh orpo

# 7. 停止容器
bash scripts/docker_run.sh stop
```

### 选项 B：原生 Python

```bash
# 1. 安装依赖
pip install torch transformers datasets accelerate peft trl bitsandbytes

# 2. 下载数据 + QLoRA 训练
bash scripts/sft_1080.sh full

# 3. 测试
bash scripts/sft_1080.sh test

# 4.（可选）ORPO 对齐
bash scripts/orpo_1080.sh sft
```

## 训练流水线（三层训练）

```
Phase 1: 预训练（从零训练模式）           Phase 2: SFT 微调           Phase 3: ORPO 对齐
┌────────────────────────┐           ┌──────────────────┐        ┌──────────────────┐
│  nanoLLM 108M          │           │  Qwen2.5-0.5B    │        │  SFT 模型        │
│  自己从零训练           │  导入     │  + QLoRA 微调     │  导入  │  + ORPO 偏好对齐  │
│  5B tokens, 3-5 天     │ ─────→   │  UltraChat+Dolly  │ ────→  │  UltraFeedback   │
│                        │          │  6-12 小时        │        │  2-3 小时         │
└────────────────────────┘          └──────────────────┘        └──────────────────┘
                                            ↓                           ↓
                                    可用对话模型                  对齐模型（最终）
                                    checkpoints/sft/final       checkpoints/orpo/final
```

**建议从 Phase 2 开始（SFT 微调）**，因为：
- Qwen2.5-0.5B 已经过 18T tokens 预训练，质量远超我们 108M 的预训练
- 6-12 小时即可获得可用模型，有正反馈
- 之后再并行做 Phase 1（从零训练）

## SFT 数据集

| 数据集 | 条数 | 质量 | 来源 | 状态 |
|:------|:----:|:----:|:----|:----:|
| **Dolly 15K** | 15K | ⭐⭐⭐⭐⭐ | 人工标注 | ✅ 自动下载 |
| **LIMA** | 1K | ⭐⭐⭐⭐⭐ | 少量高品质 | ✅ 自动下载 |
| **UltraChat** | 50K | ⭐⭐⭐⭐ | GPT-4 生成 | ✅ 自动下载 |
| **ShareGPT** | 20K | ⭐⭐⭐⭐⭐ | 真实用户对话 | 可选 |
| **Total** | ~86K | — | — | `auto` 模式 |

使用 `--data-path auto` 自动下载合并以上数据集。

## Docker 环境

### 文件说明

| 文件 | 用途 |
|:----|:------|
| `Dockerfile` | CUDA 12.1 + PyTorch 2.1 + Transformers 生态 |
| `docker-compose.yml` | GPU 挂载 + 卷映射 + 环境变量 |
| `scripts/docker_run.sh` | 一键管理脚本 |

### 构建细节

```
基础镜像: nvidia/cuda:12.1.0-runtime-ubuntu22.04
Python: 3.10
CUDA 架构: 6.1 (GTX 1080) + 7.5 (RTX 2060)
PyTorch: 2.1.2 (CUDA 12.1)
依赖: transformers + peft + trl + bitsandbytes + datasets
```

## 命令行参考

### SFT 训练（sft_train.py）

```bash
# 完整流程
python sft_train.py --mode full

# 指定基础模型
python sft_train.py --base-model Qwen/Qwen2.5-0.5B-Instruct

# 指定数据
python sft_train.py --data-path hf:databricks/databricks-dolly-15k

# 本地数据格式（JSONL）
# {"instruction": "...", "output": "...", "system": "..."}
python sft_train.py --data-path data/sft/custom.jsonl

# 调整训练参数
python sft_train.py \
    --batch-size 4 \              # 有效 batch size（gradient accumulation）
    --micro-batch-size 1 \        # 每步实际 batch size（受显存限制）
    --lr 2e-4 \                    # 学习率
    --epochs 3 \                   # 训练轮数
    --lora-r 16 \                  # LoRA 秩（越大越强，显存越多）
    --max-seq-len 1024             # 最大序列长度

# 导出合并权重（用于推理和 GGUF 转换）
python sft_train.py --mode export

# 测试模型
python sft_train.py --mode test --prompt "你好"
```

### ORPO 对齐（orpo_train.py）

```bash
# 在 SFT 模型上做 ORPO
python orpo_train.py \
    --base-model checkpoints/sft/merged \
    --batch-size 4 \
    --lr 1e-5 \
    --beta 0.1

# 从原始模型直接做 ORPO（单阶段）
python orpo_train.py \
    --base-model Qwen/Qwen2.5-0.5B-Instruct \
    --batch-size 4 \
    --lr 2e-5 \
    --beta 0.1 \
    --max-samples 10000
```

### 推理（inference.py，支持 SFT 输出路径）

```bash
# 交互式对话
python inference.py --checkpoint checkpoints/sft/final --mode interactive

# 单次生成
python inference.py --checkpoint checkpoints/sft/final --mode single --prompt "你好"

# GGUF 导出（用于 CPU 推理）
python inference.py --checkpoint checkpoints/sft/final --mode export-gguf
```

## GTX 1080 显存管理

GTX 1080 只有 8GB 显存，需要注意：

| 模型 | 量化 | 可用的 batch_size | 预计显存 |
|:----|:----:|:-----------------:|:--------:|
| Qwen2.5-0.5B | 4-bit NF4 | 4 (accum=1) | ~4-5GB |
| Qwen2.5-1.5B | 4-bit NF4 | 1 (accum=4) | ~5-6GB |
| SmolLM2-360M | 4-bit NF4 | 4 (accum=1) | ~3-4GB |
| Phi-4-Mini-3.8B | 4-bit NF4 | 1 (accum=8) | ~7-8GB |

如果遇到显存不足（OOM）：
```bash
# 减小 micro-batch-size
python sft_train.py --micro-batch-size 1 --batch-size 4

# 使用更小的模型
python sft_train.py --base-model HuggingFaceTB/SmolLM2-360M-Instruct

# 减小序列长度
python sft_train.py --max-seq-len 512
```

## 硬件分配方案

```
          GTX 1080 (8GB)               RTX 2060 (6GB)
          ┌─────────────────┐          ┌─────────────────┐
          │  QLoRA 微调     │          │  推理服务       │
          │  训练 6-12 小时  │  ────→  │  vLLM / llama.cpp│
          │  或 108M 预训练  │          │  GGUF Q4        │
          └─────────────────┘          └─────────────────┘
```

## 项目结构

```
nanoLLM/
├── nanoLLM/                    # Track B：从零训练核心代码
│   ├── config.py              # 模型配置（26M/108M/200M/350M）
│   ├── layers.py              # GQA, RoPE, SwiGLU, RMSNorm
│   └── model.py               # 完整模型定义
│
├── sft_train.py                # Track A：SFT 微调（QLoRA）
├── orpo_train.py               # Track A：ORPO 偏好对齐
├── train.py                    # Track B：从零预训练
├── inference.py                # 推理脚本
│
├── data/
│   └── prepare_data.py         # 数据准备
│
├── config/
│   └── train_config.yaml       # 从零训练配置
│
├── scripts/
│   ├── sft_1080.sh             # SFT 训练启动（GTX 1080）
│   ├── orpo_1080.sh            # ORPO 对齐启动
│   ├── train_108m.sh           # 从零训练启动
│   ├── infer_2060.sh           # RTX 2060 推理
│   ├── infer_cpu.sh            # CPU 推理
│   └── docker_run.sh           # Docker 管理
│
├── Dockerfile                  # Docker 构建
├── docker-compose.yml          # Docker Compose
├── requirements.txt            # 依赖清单
└── README.md                   # 本文档
```

## 参考文献

所有 SOTA 技术调研请参阅 [nanoLLM-research-report.md](nanoLLM-research-report.md)，涵盖 40+ 论文、13+ 开源项目、10+ 推理框架。
