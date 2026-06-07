#!/usr/bin/env python3
"""
nanoLLM — 推理脚本

支持：
- GPU 推理（PyTorch 直接推理）
- CPU 推理（PyTorch / llama.cpp GGUF）
- GGUF 导出（用于 llama.cpp）
- 交互式对话模式
- AWQ 量化（用于 vLLM）

用法:
    # 交互式对话（GPU）
    python inference.py --checkpoint checkpoints/final.pt --device cuda

    # 交互式对话（CPU）
    python inference.py --checkpoint checkpoints/final.pt --device cpu

    # 交互式对话（Mac Apple Silicon）
    python inference.py --checkpoint checkpoints/final.pt --device mps

    # 单次生成
    python inference.py --checkpoint checkpoints/final.pt --prompt "Hello, world!" --max-new-tokens 128

    # GGUF 导出
    python inference.py --checkpoint checkpoints/final.pt --export-gguf --gguf-path model.gguf

    # GGUF 推理（使用 llama.cpp）
    python inference.py --gguf-path model.gguf --prompt "Hello" --device cpu
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

import torch


def load_model(checkpoint_path: str, device: str = "cuda"):
    """加载训练好的模型"""
    from nanoLLM import NanoLLMForCausalLM, get_model_config

    print(f"加载 checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # 从 checkpoint 获取配置
    config = checkpoint.get("config", None)
    if config and "model" in config:
        model_name = config["model"]["name"]
    else:
        model_name = "108m"

    model_config = get_model_config(model_name)
    model = NanoLLMForCausalLM(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型加载成功: {model_name} ({total_params/1e6:.2f}M 参数)")
    print(f"设备: {device}")

    return model, model_config


def generate_text(
    model,
    prompt: str,
    tokenizer_dir: str = "data/tokenizer",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    device: str = "cuda",
) -> str:
    """从文本 prompt 生成文本"""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    model.eval()

    # 编码 prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # 生成
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
    )

    # 解码
    output = tokenizer.decode(generated[0], skip_special_tokens=True)
    return output


@torch.no_grad()
def generate_from_ids(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
) -> torch.Tensor:
    """从 token IDs 生成（已经在模型配置中的 tokenizer）"""
    return model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=model.config.eos_token_id,
    )


def interactive_chat(model, tokenizer_dir: str = "data/tokenizer", device: str = "cuda"):
    """交互式对话模式"""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    print(f"\n{'='*60}")
    print("nanoLLM 交互式对话")
    print(f"设备: {device}")
    print("输入 'quit' 退出, 'clear' 清空历史")
    print(f"{'='*60}\n")

    history = []

    while True:
        try:
            user_input = input("👤 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break
        if user_input.lower() == "clear":
            history = []
            print("历史已清空")
            continue
        if not user_input:
            continue

        # 构建带历史的消息
        context = "\n".join(history[-4:]) + f"\nUser: {user_input}\nAssistant:"

        input_ids = tokenizer.encode(context, return_tensors="pt").to(device)

        # 生成
        t0 = time.time()
        generated = model.generate(
            input_ids,
            max_new_tokens=256,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
        )
        elapsed = time.time() - t0

        output = tokenizer.decode(generated[0], skip_special_tokens=False)
        # 提取新生成的部分
        new_text = output[len(context):].strip()

        # 计算生成速度
        new_tokens = generated.shape[1] - input_ids.shape[1]
        tok_s = new_tokens / max(0.001, elapsed)

        print(f"🤖 > {new_text}")
        print(f"     (生成 {new_tokens} tokens, {tok_s:.1f} tok/s, {elapsed:.2f}s)\n")

        history.append(f"User: {user_input}")
        history.append(f"Assistant: {new_text}")


def benchmark(model, tokenizer_dir: str, device: str = "cuda"):
    """推理基准测试"""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    print(f"\n{'='*60}")
    print("推理基准测试")
    print(f"{'='*60}")

    test_prompts = [
        "Hello, how are you?",
        "The meaning of life is",
        "In the beginning, God created",
        "Python is a programming language that",
    ]

    for prompt in test_prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        prompt_len = input_ids.shape[1]

        # Warmup
        _ = model.generate(input_ids, max_new_tokens=1)

        # 基准测试
        torch.cuda.synchronize() if device == "cuda" else None
        t0 = time.time()

        for _ in range(5):
            output = model.generate(input_ids, max_new_tokens=100, temperature=0.7)

        torch.cuda.synchronize() if device == "cuda" else None
        elapsed = time.time() - t0

        total_tokens = 5 * 100
        tok_s = total_tokens / elapsed

        print(f"  prompt={prompt_len:>3d} tokens: {tok_s:.0f} tok/s")

    print()


# ============================================================
# GGUF 导出
# ============================================================

def export_to_gguf(checkpoint_path: str, output_path: str = "model.gguf"):
    """
    导出模型为 GGUF 格式（用于 llama.cpp CPU 推理）

    GGUF 是 llama.cpp 的模型格式，支持：
    - CPU 推理（量化到 4-bit）
    - GPU 加速（Metal/CUDA）
    - 跨平台兼容

    当前为占位实现 — 完整 GGUF 导出需要:
    pip install llama-cpp-python 或使用 convert.py
    """
    print(f"导出 GGUF: {checkpoint_path} → {output_path}")

    # 方法 1: 通过 llama.cpp 的 convert.py
    print("\n方法 1: 使用 llama.cpp 工具链")
    print(f"  pip install llama-cpp-python")
    print(f"  # 或者克隆 llama.cpp:")
    print(f"  git clone https://github.com/ggerganov/llama.cpp")
    print(f"  python llama.cpp/convert.py {checkpoint_path} --outfile {output_path}")

    # 方法 2: 通过 llama.cpp 加载 PyTorch 模型
    print("\n方法 2: 直接使用 Python 加载")
    print(f"  from llama_cpp import Llama")
    print(f"  llm = Llama(model_path=\"{output_path}\")")

    # 方法 3: 手动转换（简化版 — 后续将实现完整转换器）
    print("\n方法 3: 导出为 SafeTensors（兼容格式）")
    export_to_safetensors(checkpoint_path, output_path.replace(".gguf", ""))


def export_to_safetensors(checkpoint_path: str, output_dir: str):
    """导出为 SafeTensors 格式（HuggingFace 兼容）"""
    from nanoLLM import NanoLLMForCausalLM, get_model_config

    os.makedirs(output_dir, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    model_name = config.get("model", {}).get("name", "108m")
    model_config = get_model_config(model_name)

    model = NanoLLMForCausalLM(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 保存为 HuggingFace 格式
    try:
        model.save_pretrained(output_dir, safe_serialization=True)
        print(f"SafeTensors 已保存至: {output_dir}")
    except Exception as e:
        print(f"保存失败: {e}")
        print("请安装 safetensors: pip install safetensors")


# ============================================================
# AWQ 量化（用于 vLLM 推理加速）
# ============================================================

def quantize_awq(
    checkpoint_path: str,
    output_path: str = "model-awq",
    bits: int = 4,
    group_size: int = 128,
):
    """
    AWQ 量化 — 用于 vLLM 等推理框架

    AWQ (Activation-aware Weight Quantization) 通过保护
    激活值较大的权重通道来减少量化损失。

    本函数为占位 — 实际 AWQ 量化需安装 autoawq
    """
    print(f"AWQ 量化: {checkpoint_path} → {output_path} ({bits}-bit)")
    print("\n安装 autoawq:")
    print("  pip install autoawq")
    print("\n量化命令:")
    print(f"  from awq import AutoAWQForCausalLM")
    print(f"  model = AutoAWQForCausalLM.from_pretrained(checkpoint_path)")
    print(f"  model.quantize(tokenizer, quant_config={{\"bits\": {bits}, \"group_size\": {group_size}}})")
    print(f"  model.save_pretrained(output_path)")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="nanoLLM 推理")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="模型 checkpoint 路径")
    parser.add_argument("--model", type=str, default="108m",
                        help="模型大小（无 checkpoint 时）")

    # 推理模式
    parser.add_argument("--mode", type=str, default="interactive",
                        choices=["interactive", "single", "benchmark",
                                 "export-gguf", "export-safetensors", "quantize-awq"])
    parser.add_argument("--prompt", type=str, default=None,
                        help="生成 prompt（single 模式）")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="采样温度")
    parser.add_argument("--top-k", type=int, default=50,
                        help="Top-K 采样")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-P (nucleus) 采样")

    # 设备
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu", "mps"],
                        help="推理设备")

    # 导出
    parser.add_argument("--gguf-path", type=str, default="model.gguf",
                        help="GGUF 输出路径")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="导出目录")

    # Tokenizer
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer",
                        help="Tokenizer 路径")

    return parser.parse_args()


def main():
    args = parse_args()

    # 自动选择设备
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"使用设备: {device}")

    # 导出模式（不需要加载模型）
    if args.mode == "export-gguf":
        export_to_gguf(
            checkpoint_path=args.checkpoint or "checkpoints/final.pt",
            output_path=args.gguf_path,
        )
        return

    if args.mode == "export-safetensors":
        export_to_safetensors(
            checkpoint_path=args.checkpoint or "checkpoints/final.pt",
            output_dir=args.output_dir or "checkpoints/hf-model",
        )
        return

    if args.mode == "quantize-awq":
        quantize_awq(
            checkpoint_path=args.checkpoint or "checkpoints/final.pt",
            output_path=args.output_dir or "checkpoints/awq-model",
        )
        return

    # 加载模型
    if args.checkpoint:
        model, model_config = load_model(args.checkpoint, device)
    else:
        # 创建随机权重模型（仅用于测试形状/速度）
        from nanoLLM import create_model
        model = create_model(args.model)
        model.to(device)
        model.eval()
        model_config = model.config

    # 推理模式
    if args.mode == "interactive":
        interactive_chat(model, args.tokenizer_dir, device)

    elif args.mode == "single":
        if not args.prompt:
            print("请提供 --prompt")
            return
        output = generate_text(
            model, args.prompt, args.tokenizer_dir,
            args.max_new_tokens, args.temperature,
            args.top_k, args.top_p, device,
        )
        print(f"\nPrompt: {args.prompt}")
        print(f"Output: {output}\n")

    elif args.mode == "benchmark":
        benchmark(model, args.tokenizer_dir, device)


if __name__ == "__main__":
    main()
