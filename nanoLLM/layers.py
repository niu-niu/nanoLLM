"""
nanoLLM — 核心层实现

实现以下 SOTA 技术：
1. RMSNorm — Llama 风格的归一化
2. RoPE — 旋转位置编码
3. GQA — 分组查询注意力（Qwen2.5 风格，极简 KV 头）
4. SwiGLU — 比 ReLU/GELU 更好的激活
5. Transformer Block — 完整解码器块
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===== 1. RMSNorm — 无偏置的简化 LayerNorm =====

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    论文: https://arxiv.org/abs/1910.07467
    比 LayerNorm 少计算均值和偏置，节省约 10-20% 开销

    公式: RMSNorm(x) = x / RMS(x) * γ
    其中: RMS(x) = sqrt(mean(x²) + ε)
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, seq_len, dim]"""
        # 计算 RMS: sqrt(mean(x²))
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x_normed = x / rms
        return x_normed * self.weight


# ===== 2. RoPE — 旋转位置编码 =====

class RotaryEmbedding(nn.Module):
    """
    旋转位置编码 (RoPE)
    论文: https://arxiv.org/abs/2104.09864

    原理：将位置信息通过旋转变换注入 Q 和 K
    q = R(θ_m) · q_orig, k = R(θ_n) · k_orig
    q·k = q_orig^T · R(θ_{n-m}) · k_orig → 仅依赖于相对位置

    NTK-aware 扩展：高频部分保留原频率，低频部分缩放
    """

    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 10000.0,
                 scaling: Optional[dict] = None):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # NTK-aware scaling（用于长度外推）
        scale_factor = 1.0
        if scaling and scaling.get("type") == "linear":
            scale_factor = scaling.get("factor", 1.0)

        # 计算频率: θ_i = theta^(-2i/dim)
        # 频率从 theta^(-0/dim) 到 theta^(-(dim-2)/dim)，每步取 2 个维度
        freq_bands = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        if scale_factor != 1.0:
            # NTK-aware: 高频部分保持，低频部分缩放
            # 改进公式: base = theta * scale_factor^(dim/(dim-2))
            new_theta = theta * (scale_factor ** (dim / (dim - 2)))
            inv_freq = 1.0 / (new_theta ** freq_bands)
        else:
            inv_freq = 1.0 / (theta ** freq_bands)

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算 cos 和 sin 值

        Args:
            x: 输入 [batch, seq_len, n_heads, head_dim]
            position_ids: [batch, seq_len]
        Returns:
            cos, sin: [batch, seq_len, 1, head_dim]
        """
        # inv_freq: [dim/2] → [1, 1, dim/2] 用于广播
        # 广播逻辑: position_ids [batch, seq_len, 1] × inv_freq [1, 1, dim/2] = [batch, seq_len, dim/2]
        inv_freq = self.inv_freq[None, None, :].float()  # [1, 1, dim/2]
        position_ids = position_ids[:, :, None].float()   # [batch, seq_len, 1]

        # freqs: [batch, seq_len, dim/2]
        freqs = position_ids * inv_freq

        # 拼接成 [batch, seq_len, dim]
        emb = torch.cat([freqs, freqs], dim=-1)

        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将 x 的后半部分取负后拼接到前半部分前面"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    对 Q 和 K 应用 RoPE

    公式: q_rotated = q * cos + rotate_half(q) * sin

    Args:
        q: [batch, seq_len, n_heads, head_dim]
        k: [batch, seq_len, n_kv_heads, head_dim]
        cos: [batch, seq_len, 1, head_dim]
        sin: [batch, seq_len, 1, head_dim]
    """
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ===== 3. GQA — 分组查询注意力 =====

class GroupedQueryAttention(nn.Module):
    """
    分组查询注意力 (GQA)
    论文: https://arxiv.org/abs/2305.13245

    在 MHA（每查询头独立 K/V）和 MQA（所有头共享 K/V）之间折衷。
    多个查询头共享一组 K/V 头，大幅减少 KV cache 同时保持模型质量。

    本实现参考 Qwen2.5 的极简风格（KV 头极少）。

    关键设计：
    - n_heads 查询头 vs n_kv_heads KV 头
    - 每组 n_heads // n_kv_heads 个查询头共享一组 K/V
    """

    def __init__(self, config):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.n_head_dim
        self.n_rep = self.n_heads // self.n_kv_heads  # 每个 KV 头服务的查询头数

        # Q/K/V/O 投影
        self.q_proj = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
            scaling=config.rope_scaling,
        )

    def _expand_kv(
        self, x: torch.Tensor, n_rep: int
    ) -> torch.Tensor:
        """
        将 KV 头扩展到与 Q 头数量匹配（通过重复）

        Args:
            x: [batch, seq_len, n_kv_heads, head_dim]
            n_rep: 每个 KV 头需要重复的次数
        Returns:
            [batch, seq_len, n_heads, head_dim]
        """
        if n_rep == 1:
            return x
        batch, seq_len, n_kv_heads, head_dim = x.shape
        return (
            x[:, :, :, None, :]          # [batch, seq_len, n_kv_heads, 1, head_dim]
            .expand(batch, seq_len, n_kv_heads, n_rep, head_dim)
            .reshape(batch, seq_len, n_kv_heads * n_rep, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        """
        Args:
            x: [batch, seq_len, dim]
            position_ids: [batch, seq_len]
            attention_mask: [batch, 1, seq_len, total_len]
            past_key_value: (k_cache, v_cache) 或 None
            use_cache: 是否返回 KV cache
        Returns:
            output: [batch, seq_len, dim]
            present_key_value: (k, v) 或 None
        """
        batch, seq_len, _ = x.shape

        # 投影到 Q/K/V
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # RoPE (仅应用于 Q 和 K)
        cos, sin = self.rotary_emb(q, position_ids)
        cos = cos.unsqueeze(-2)  # [batch, seq_len, 1, head_dim]
        sin = sin.unsqueeze(-2)  # [batch, seq_len, 1, head_dim]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # KV cache 拼接（推理时使用）
        if past_key_value is not None:
            k_cache, v_cache = past_key_value
            k = torch.cat([k_cache, k], dim=1)
            v = torch.cat([v_cache, v], dim=1)

        present_key_value = (k, v) if use_cache else None

        # 扩展 KV 头以匹配 Q 头数
        k = self._expand_kv(k, self.n_rep)
        v = self._expand_kv(v, self.n_rep)

        # 注意力计算（使用 PyTorch scaled_dot_product_attention）
        # 它会自动处理 mask 并使用 FlashAttention（如果可用）
        q = q.transpose(1, 2)  # [batch, n_heads, seq_len, head_dim]
        k = k.transpose(1, 2)  # [batch, n_heads, total_len, head_dim]
        v = v.transpose(1, 2)  # [batch, n_heads, total_len, head_dim]

        output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=attention_mask is None and past_key_value is None,
        )

        output = output.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.o_proj(output)

        return output, present_key_value


# ===== 4. SwiGLU FFN =====

class SwiGLUFFN(nn.Module):
    """
    SwiGLU 前馈网络
    论文: https://arxiv.org/abs/2002.05202 (GLU Variants Improve Transformer)

    公式: SwiGLU(x) = (SiLU(x·W_gate) ⊙ x·W_up) · W_down

    相比标准 ReLU FFN（1个矩阵乘），SwiGLU 用 3 个矩阵乘
    但为了保持 FLOPs 一致，中间维度通常取 2/3 到 8/3 * dim

    优势：
    - 比 ReLU/GELU 更好的质量（~0.2-0.5 ppl 改善）
    - Llama, Mistral, Qwen, Gemma 等模型的标配
    """

    def __init__(self, dim: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, dim]
        Returns:
            [batch, seq_len, dim]
        """
        gate = F.silu(self.gate_proj(x))  # SiLU = Swish
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ===== 5. Transformer Block =====

class TransformerBlock(nn.Module):
    """
    完整的 Transformer 解码器块
    架构: Pre-RMSNorm → GQA → Residual → Pre-RMSNorm → SwiGLU FFN → Residual

    采用 Pre-norm 架构（在 Attention/FFN 之前归一化），
    这是 Llama/Mistral/Qwen 的标准做法，训练更稳定。
    """

    def __init__(self, layer_id: int, config):
        super().__init__()
        self.layer_id = layer_id

        # 注意力
        self.self_attn = GroupedQueryAttention(config)

        # FFN
        self.mlp = SwiGLUFFN(config.dim, config.intermediate_size)

        # 归一化（Pre-norm）
        self.input_layernorm = RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        """
        Args:
            x: [batch, seq_len, dim]
        Returns:
            hidden_states: [batch, seq_len, dim]
            present_key_value: 当前层的 KV cache
        """
        # Pre-norm → Attention → Residual
        residual = x
        hidden_states = self.input_layernorm(x)
        hidden_states, present_key_value = self.self_attn(
            hidden_states,
            position_ids,
            attention_mask,
            past_key_value,
            use_cache,
        )
        hidden_states = residual + hidden_states

        # Pre-norm → FFN → Residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value
