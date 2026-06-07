"""
nanoLLM — 在单 GPU 上从零训练小规模语言模型

项目目标：
- 参数量: 108M-350M（MobileLLM 原则）
- 训练硬件: GTX 1080 (8GB) 或 RTX 2060 (6GB)
- 训练时间: 1 周以内
- 推理硬件: 单 GPU 或 CPU（llama.cpp)

SOTA 技术集成：
- GQA (Grouped Query Attention) — Qwen2.5 风格
- SwiGLU FFN — Llama 系列标准
- RoPE — 旋转位置编码
- RMSNorm — 简化 LayerNorm
- Embedding 共享 — MobileLLM 原则
- WSD 调度器 — MiniCPM 的 Warmup-Stable-Decay
"""

__version__ = "0.1.0"

from .config import ModelConfig, get_model_config, CONFIG_REGISTRY
from .model import NanoLLMModel, NanoLLMForCausalLM, create_model
