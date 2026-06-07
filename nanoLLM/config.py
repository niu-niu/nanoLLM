"""
nanoLLM — 模型配置
支持从 26M 到 350M 的多档位配置，参考 MobileLLM 和 Qwen2.5 的架构选择
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """模型架构配置 — 深而瘦（MobileLLM 核心原则）"""

    # 基础架构
    dim: int = 768                      # 隐藏层维度
    n_layers: int = 16                  # Transformer 层数（深而瘦）
    n_heads: int = 12                   # 查询头数
    n_kv_heads: int = 4                 # KV 头数（GQA，头数少=内存省）
    head_dim: Optional[int] = None      # 默认自动计算: dim // n_heads
    intermediate_size: Optional[int] = None  # FFN 中间维度

    # Tokenizer
    vocab_size: int = 16384             # 词表大小（小模型用小词表更高效）
    max_seq_len: int = 1024             # 最大序列长度
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    # 激活函数
    hidden_act: str = "silu"            # SwiGLU 使用 SiLU

    # 归一化
    rms_norm_eps: float = 1e-6          # RMSNorm epsilon

    # 位置编码
    rope_theta: float = 10000.0         # RoPE base frequency
    rope_scaling: Optional[dict] = None # NTK-aware scaling: {"type": "linear", "factor": 1.0}

    # 其他
    use_cache: bool = True              # 推理时使用 KV cache
    tie_word_embeddings: bool = True    # 共享输入/输出 Embedding（MobileLLM 原则）
    gradient_checkpointing: bool = False
    output_attentions: bool = False

    @property
    def n_head_dim(self) -> int:
        return self.head_dim or (self.dim // self.n_heads)

    @property
    def n_ff(self) -> int:
        """SwiGLU FFN 中间维度，参考 LLaMA: 约 8/3 * dim 然后对齐到 256 的倍数"""
        if self.intermediate_size:
            return self.intermediate_size
        return ((int(8 * self.dim / 3)) // 256 + 1) * 256

    def get_total_params(self) -> int:
        """估算总参数量（不含 embedding 共享节省）"""
        head_dim = self.n_head_dim
        ff = self.n_ff

        # Embedding（输入+输出）
        emb_params = 2 * self.vocab_size * self.dim if not self.tie_word_embeddings else self.vocab_size * self.dim

        # 每层参数
        per_layer = (
            self.dim * (self.n_heads * head_dim)      # q_proj
            + self.dim * (self.n_kv_heads * head_dim)  # k_proj
            + self.dim * (self.n_kv_heads * head_dim)  # v_proj
            + (self.n_heads * head_dim) * self.dim      # o_proj
            + self.dim * ff                             # gate_proj
            + self.dim * ff                             # up_proj
            + ff * self.dim                             # down_proj
            + self.dim * 2                              # 2x RMSNorm
        )

        total = emb_params + per_layer * self.n_layers + self.dim  # final norm
        return total

    def __post_init__(self):
        # 自动计算 intermediate_size
        if self.intermediate_size is None:
            self.intermediate_size = self.n_ff


# ===== 预定义配置 =====

@dataclass
class MiniMind26MConfig(ModelConfig):
    """26M — MiniMind 等效，用于快速原型验证"""
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    vocab_size: int = 6400
    max_seq_len: int = 512


@dataclass
class NanoLLM108MConfig(ModelConfig):
    """108M — 核心目标，GTX 1080 可训"""
    dim: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    vocab_size: int = 16384
    max_seq_len: int = 1024


@dataclass
class NanoLLM200MConfig(ModelConfig):
    """200M — 进阶目标"""
    dim: int = 896
    n_layers: int = 20
    n_heads: int = 14
    n_kv_heads: int = 4
    vocab_size: int = 16384
    max_seq_len: int = 2048


@dataclass
class NanoLLM350MConfig(ModelConfig):
    """350M — 终极目标，接近 MobileLLM-350M"""
    dim: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    vocab_size: int = 16384
    max_seq_len: int = 2048


# 配置注册表
CONFIG_REGISTRY = {
    "26m": MiniMind26MConfig,
    "108m": NanoLLM108MConfig,
    "200m": NanoLLM200MConfig,
    "350m": NanoLLM350MConfig,
}


def get_model_config(name: str) -> ModelConfig:
    """通过名称获取配置"""
    name = name.lower().replace("-", "").replace("_", "")
    if name not in CONFIG_REGISTRY:
        raise ValueError(f"未知配置: {name}，可选: {list(CONFIG_REGISTRY.keys())}")
    return CONFIG_REGISTRY[name]()
