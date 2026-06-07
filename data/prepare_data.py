#!/usr/bin/env python3
"""
nanoLLM — 数据准备管线

从原始文本到预分词训练数据 (.bin 格式)

流程:
1. 训练 BPE Tokenizer
2. 下载并过滤数据集
3. 分词 → token IDs
4. 保存为 int16 .bin 文件

用法:
    # 完整流程（从头训练 tokenizer + 准备数据）
    python data/prepare_data.py --mode full --dataset slim-pajama --output data/train

    # 只训练 tokenizer
    python data/prepare_data.py --mode tokenizer --vocab-size 16384

    # 只分词已有文本
    python data/prepare_data.py --mode tokenize --input data/raw --output data/train

    # 下载特定数据集
    python data/prepare_data.py --mode download --dataset fineweb-edu --size 10B
"""

import argparse
import os
import sys
import math
import json
import glob
import random
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm


# ============================================================
# Tokenizer 训练
# ============================================================

def train_tokenizer(
    input_files: list,
    vocab_size: int = 16384,
    output_dir: str = "data/tokenizer",
):
    """
    训练 BPE tokenizer

    nanoLLM 使用比主流模型更小的词表 (16K vs 32K-200K)，
    原因是：
    - 小模型用小词表更高效（embedding 层占参数比例更小）
    - 训练数据量有限时，稀疏词表难以充分学习
    - 推理时 embedding 查找更少，延迟更低

    Args:
        input_files: 训练 tokenizer 的文本文件列表
        vocab_size: 词表大小
        output_dir: 保存路径
    """
    try:
        from tokenizers import (
            Tokenizer,
            models,
            normalizers,
            pre_tokenizers,
            decoders,
            trainers,
        )
    except ImportError:
        print("安装 tokenizers: pip install tokenizers")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # 创建 BPE tokenizer
    tokenizer = Tokenizer(models.BPE())

    # 归一化（小模型不需要复杂归一化，减少词表浪费）
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),                # Unicode 标准化
        normalizers.Replace(r"\s+", " "),  # 合并空白
    ])

    # 预分词（字节级别，覆盖所有字符）
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # 解码器
    tokenizer.decoder = decoders.ByteLevel()

    # 设置特殊 token
    tokenizer.add_special_tokens(["[PAD]", "[BOS]", "[EOS]", "[UNK]"])

    # 训练器
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size - 4,  # 减去特殊 token
        special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
        min_frequency=2,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    print(f"训练 tokenizer (vocab_size={vocab_size})...")
    tokenizer.train(input_files, trainer)

    # 保存
    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)

    # 同时保存 HuggingFace 格式
    try:
        from transformers import PreTrainedTokenizerFast
        hf_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            bos_token="[BOS]",
            eos_token="[EOS]",
            pad_token="[PAD]",
            unk_token="[UNK]",
        )
        hf_tokenizer.save_pretrained(output_dir)
        print(f"Tokenizer 已保存至 {output_dir} (JSON + HF 格式)")
    except ImportError:
        print(f"Tokenizer 已保存至 {output_dir} (JSON 格式)")

    return tokenizer


# ============================================================
# 数据下载
# ============================================================

def download_dataset(dataset_name: str, output_dir: str, target_size: str = "10B"):
    """
    下载数据集

    支持:
    - slim-pajama: 627B tokens, RedPajama 去重版
    - fineweb: 15T tokens, Common Crawl 精炼版
    - fineweb-edu: 1.3T tokens, 高质量教育内容
    - cosmopedia: 30B+ tokens, 合成数据
    """
    print(f"下载数据集: {dataset_name} (目标: {target_size})")
    os.makedirs(output_dir, exist_ok=True)

    if dataset_name in ("slim-pajama", "slim_pajama"):
        # SlimPajama 627B — HuggingFace datasets 加载
        url = "https://huggingface.co/datasets/cerebras/SlimPajama-627B"
        print(f"参考: {url}")
        print("使用 HuggingFace datasets 加载:")
        print(f"  from datasets import load_dataset")
        print(f"  ds = load_dataset('cerebras/SlimPajama-627B', split='train')")

    elif dataset_name == "fineweb":
        url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb"
        print(f"参考: {url}")
        print("使用 HuggingFace datasets 加载:")
        print(f"  ds = load_dataset('HuggingFaceFW/fineweb', split='train', streaming=True)")

    elif dataset_name == "fineweb-edu":
        url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
        print(f"参考: {url}")
        print("使用 HuggingFace datasets 加载:")

    elif dataset_name == "cosmopedia":
        url = "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia"
        print(f"参考: {url}")

    else:
        print(f"未知数据集: {dataset_name}")
        print("可选: slim-pajama, fineweb, fineweb-edu, cosmopedia")


# ============================================================
# 文本分词 → .bin 文件
# ============================================================

def load_tokenizer(tokenizer_dir: str):
    """加载训练好的 tokenizer"""
    json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    hf_path = os.path.join(tokenizer_dir, "tokenizer_config.json")

    if os.path.exists(hf_path):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        print(f"加载 HF tokenizer (vocab_size={tokenizer.vocab_size})")
        return tokenizer
    elif os.path.exists(json_path):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(json_path)
        print(f"加载 tokenizers 格式 tokenizer")
        return tokenizer
    else:
        raise FileNotFoundError(f"未找到 tokenizer: {tokenizer_dir}")


def tokenize_file(
    input_path: str,
    output_path: str,
    tokenizer,
    max_length: int = 1024,
    min_length: int = 50,
):
    """
    将文本文件分词并保存为 .bin 格式

    .bin 格式: 连续的 int16 token IDs
    参考 nanoGPT 的数据格式，兼容性最佳

    Args:
        input_path: 输入文本文件或目录
        output_path: 输出 .bin 文件路径
        tokenizer: 分词器
        max_length: 最大序列长度（超长截断）
        min_length: 最小序列长度（过短丢弃）
    """
    all_tokens = []

    # 读取输入
    if os.path.isfile(input_path):
        files = [input_path]
    else:
        files = sorted(glob.glob(os.path.join(input_path, "*.txt")))
        files += sorted(glob.glob(os.path.join(input_path, "*.jsonl")))

    print(f"分词 {len(files)} 个文件...")

    for file_path in tqdm(files, desc="Tokenizing"):
        if file_path.endswith(".jsonl"):
            # JSONL 格式
            with open(file_path, "r") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        text = data.get("text", data.get("content", ""))
                        if len(text) >= min_length:
                            tokens = tokenizer.encode(text)
                            if hasattr(tokens, "ids"):
                                tokens = tokens.ids
                            if len(tokens) >= min_length:
                                all_tokens.extend(tokens[:max_length])
                    except:
                        pass
        else:
            # 纯文本格式
            with open(file_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if len(line) >= min_length:
                        tokens = tokenizer.encode(line)
                        if hasattr(tokens, "ids"):
                            tokens = tokens.ids
                        if len(tokens) >= min_length:
                            all_tokens.extend(tokens[:max_length])

    # 保存为 .bin
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    arr = np.array(all_tokens, dtype=np.uint16)
    arr.tofile(output_path)
    print(f"保存 {len(arr):,} tokens 到 {output_path}")
    print(f"  文件大小: {os.path.getsize(output_path) / 1e6:.1f} MB")

    return len(arr)


def prepare_from_huggingface(
    dataset_name: str,
    tokenizer,
    output_dir: str,
    max_samples: Optional[int] = None,
    val_split: float = 0.01,
    seq_len: int = 1024,
):
    """
    从 HuggingFace datasets 直接下载并分词

    使用 streaming=True 减少内存占用。
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("安装 datasets: pip install datasets")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    ds = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
    )

    train_tokens = []
    val_tokens = []

    print(f"处理数据集: {dataset_name}")
    for i, example in enumerate(tqdm(ds, desc="Processing")):
        if max_samples and i >= max_samples:
            break

        text = example.get("text", example.get("content", ""))
        if len(text) < 50:
            continue

        tokens = tokenizer.encode(text)
        if hasattr(tokens, "ids"):
            tokens = tokens.ids

        if len(tokens) < 50:
            continue

        # 验证集分割
        if random.random() < val_split:
            val_tokens.extend(tokens[:seq_len * 10])
        else:
            train_tokens.extend(tokens[:seq_len * 10])

    # 保存
    for name, tokens in [("train", train_tokens), ("val", val_tokens)]:
        if tokens:
            output_path = os.path.join(output_dir, f"{name}.bin")
            arr = np.array(tokens, dtype=np.uint16)
            arr.tofile(output_path)
            print(f"{name}: {len(arr):,} tokens → {output_path}")

    return len(train_tokens)


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="nanoLLM 数据准备")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "tokenizer", "download", "tokenize", "hf"],
                        help="运行模式")

    # Tokenizer
    parser.add_argument("--vocab-size", type=int, default=16384,
                        help="词表大小")
    parser.add_argument("--tokenizer-input", type=str, nargs="+",
                        default=["data/raw"],
                        help="训练 tokenizer 的输入文本路径")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer",
                        help="Tokenizer 保存/加载路径")

    # 数据
    parser.add_argument("--dataset", type=str, default="slim-pajama",
                        choices=["slim-pajama", "fineweb", "fineweb-edu", "cosmopedia"],
                        help="数据集")
    parser.add_argument("--size", type=str, default="10B",
                        help="目标数据量")

    # 分词
    parser.add_argument("--input", type=str, default="data/raw",
                        help="输入文本路径")
    parser.add_argument("--output", type=str, default="data/train",
                        help="输出数据路径")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最大处理样本数")
    parser.add_argument("--seq-len", type=int, default=1024,
                        help="序列长度")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "tokenizer":
        train_tokenizer(
            input_files=args.tokenizer_input,
            vocab_size=args.vocab_size,
            output_dir=args.tokenizer_dir,
        )

    elif args.mode == "download":
        download_dataset(args.dataset, args.output, args.size)

    elif args.mode == "tokenize":
        tokenizer = load_tokenizer(args.tokenizer_dir)
        output_path = os.path.join(args.output, "data.bin")
        tokenize_file(
            input_path=args.input,
            output_path=output_path,
            tokenizer=tokenizer,
            max_length=args.seq_len * 10,
        )

    elif args.mode == "hf":
        tokenizer = load_tokenizer(args.tokenizer_dir)
        prepare_from_huggingface(
            dataset_name=f"HuggingFaceFW/fineweb-edu",
            tokenizer=tokenizer,
            output_dir=args.output,
            max_samples=args.max_samples,
            seq_len=args.seq_len,
        )

    elif args.mode == "full":
        print("=== nanoLLM 数据准备（完整流程）===")
        print("步骤 1: 下载数据集")
        download_dataset(args.dataset, args.output, args.size)
        print("\n步骤 2: 训练 Tokenizer")
        train_tokenizer(
            input_files=args.tokenizer_input,
            vocab_size=args.vocab_size,
            output_dir=args.tokenizer_dir,
        )
        print("\n步骤 3: 分词并保存")
        tokenizer = load_tokenizer(args.tokenizer_dir)
        output_path = os.path.join(args.output, "train.bin")
        tokenize_file(
            input_path=args.input,
            output_path=output_path,
            tokenizer=tokenizer,
            max_length=args.seq_len * 10,
        )
        print(f"\n完成！数据已准备至: {args.output}")


if __name__ == "__main__":
    main()
