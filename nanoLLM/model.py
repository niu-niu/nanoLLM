"""
nanoLLM — 完整语言模型定义

架构:
- Pre-norm Transformer Decoder（Llama 风格）
- GQA 注意力（Qwen2.5 风格）
- SwiGLU FFN
- RoPE 位置编码
- RMSNorm 归一化
- Embedding 共享（MobileLLM 原则）
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from .config import ModelConfig, get_model_config
from .layers import RMSNorm, TransformerBlock


class NanoLLMModel(nn.Module):
    """
    nanoLLM 基础模型（不含 LM Head）

    输入：token IDs → Embedding → N×Transformer Block → RMSNorm
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token Embedding
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)

        # Transformer 层（堆叠多个 decoder block）
        self.layers = nn.ModuleList([
            TransformerBlock(i, config) for i in range(config.n_layers)
        ])

        # 最终归一化
        self.norm = RMSNorm(config.dim, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [batch, seq_len]
            position_ids: [batch, seq_len]，如 None 则自动从 0 开始
            attention_mask: [batch, 1, seq_len, total_len]
            past_key_values: list of (k_cache, v_cache) for each layer
            use_cache: 是否返回 KV cache
        Returns:
            dict with:
                last_hidden_state: [batch, seq_len, dim]
                past_key_values: list of (k, v) tuples（如果 use_cache）
        """
        batch, seq_len = input_ids.shape
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        # 自动生成 position_ids
        if position_ids is None:
            if past_key_values is not None and past_key_values[0] is not None:
                # 增量解码，从 past length 开始
                past_len = past_key_values[0][0].shape[1]
                position_ids = torch.arange(
                    past_len, past_len + seq_len,
                    device=input_ids.device
                ).unsqueeze(0).expand(batch, -1)
            else:
                position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch, -1)

        # Embedding
        hidden_states = self.embed_tokens(input_ids)

        # 逐层前向
        all_hidden_states = [] if output_hidden_states else None
        present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

            layer_past = past_key_values[i] if past_key_values is not None else None
            hidden_states, layer_kv = layer(
                hidden_states,
                position_ids,
                attention_mask,
                layer_past,
                use_cache,
            )

            if use_cache:
                present_key_values.append(layer_kv)

        # 最终归一化
        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        return {
            "last_hidden_state": hidden_states,
            "past_key_values": present_key_values,
            "hidden_states": all_hidden_states,
        }


class NanoLLMForCausalLM(nn.Module):
    """
    nanoLLM 因果语言模型（带 LM Head）

    完整模型：Embedding → NanoLLMModel → LM Head (linear)

    Embedding 共享：LM Head 权重 = Embedding 权重（tie_word_embeddings）
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # 基础模型
        self.model = NanoLLMModel(config)

        # LM Head（语言模型头）
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Embedding 共享 — MobileLLM 核心原则
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """使用 small init 初始化权重，确保训练稳定"""
        # 标准正态初始化（GPT-2 风格）
        self.apply(self._init_linear)

    def _init_linear(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.config.n_layers) if self.config.n_layers > 0 else 0.02
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [batch, seq_len]
            labels: [batch, seq_len] — 可选，提供时计算交叉熵损失
        Returns:
            dict with: loss（可选）, logits, past_key_values 等
        """
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs["last_hidden_state"]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift: 预测下一个 token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # 交叉熵损失
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": outputs["past_key_values"],
            "hidden_states": outputs["hidden_states"],
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        自回归文本生成（简单版，适合小规模推理）

        Args:
            input_ids: [batch, seq_len]
            max_new_tokens: 最大生成 token 数
            temperature: 采样温度（越低越确定）
            top_k: 只从前 K 个 token 采样
            top_p: nucleus 采样阈值
        Returns:
            [batch, seq_len + generated]
        """
        eos_token_id = eos_token_id if eos_token_id is not None else self.config.eos_token_id
        pad_token_id = pad_token_id if pad_token_id is not None else self.config.pad_token_id

        device = input_ids.device
        batch_size = input_ids.shape[0]

        past_key_values = None
        generated = input_ids.clone()
        unfinished = torch.ones(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            # 增量解码（除第一次外只处理最后一个 token）
            if past_key_values is not None:
                model_input = generated[:, -1:]
            else:
                model_input = generated

            outputs = self(
                input_ids=model_input,
                past_key_values=past_key_values,
                use_cache=True,
            )

            logits = outputs["logits"][:, -1, :]  # [batch, vocab]
            past_key_values = outputs["past_key_values"]

            # 温度缩放
            if temperature > 0:
                logits = logits / temperature

            # Top-K 过滤
            if top_k > 0:
                top_k_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                min_topk = top_k_values[:, -1, None]
                logits[logits < min_topk] = float("-inf")

            # Top-P (nucleus) 过滤
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # 采样
            probs = F.softmax(logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)  # [batch, 1]

            # 停止已完成的序列
            next_tokens = next_tokens * unfinished.unsqueeze(-1).long()
            next_tokens = next_tokens.masked_fill(
                ~unfinished.unsqueeze(-1), pad_token_id
            )

            generated = torch.cat([generated, next_tokens], dim=-1)

            # 检查 EOS
            unfinished = unfinished & (next_tokens.squeeze(-1) != eos_token_id)
            if not unfinished.any():
                break

        return generated


# ===== 便捷函数 =====

def create_model(model_size: str = "108m") -> NanoLLMForCausalLM:
    """创建指定大小的模型"""
    config = get_model_config(model_size)
    model = NanoLLMForCausalLM(config)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  nanoLLM-{model_size} 模型创建成功")
    print(f"  总参数量: {total_params / 1e6:.2f}M")
    print(f"  可训练参数: {trainable_params / 1e6:.2f}M")
    print(f"  配置: {config}")

    return model


__all__ = [
    "ModelConfig",
    "NanoLLMModel",
    "NanoLLMForCausalLM",
    "create_model",
    "get_model_config",
]
