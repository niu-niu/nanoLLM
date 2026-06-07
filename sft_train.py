#!/usr/bin/env python3
"""
nanoLLM — SFT 监督微调训练脚本（QLoRA）

============================================================
功能
============================================================
使用 QLoRA（4-bit 量化 + LoRA 适配器）对预训练模型进行指令微调。
GTX 1080 8GB 可微调 0.5B-1.5B 模型，1 天内完成。

============================================================
用法
============================================================

    # 1. 完整流程（下载模型 + 数据 → 训练 → 保存）
    python sft_train.py --mode full

    # 2. 指定基础模型
    python sft_train.py --base-model Qwen/Qwen2.5-0.5B-Instruct

    # 3. 使用本地数据（JSONL 格式）
    python sft_train.py --data-path data/sft/my_data.jsonl

    # 4. 恢复训练
    python sft_train.py --resume-from checkpoints/sft/checkpoint-1000

    # 5. 合并 LoRA 权重并导出
    python sft_train.py --mode export --lora-path checkpoints/sft/final

============================================================
支持的基础模型（GTX 1080 8GB）
============================================================
    - Qwen/Qwen2.5-0.5B-Instruct    ⭐ 推荐（最均衡）
    - Qwen/Qwen2.5-1.5B-Instruct     ⚠️ 需要小 batch
    - microsoft/Phi-4-Mini-Instruct  ⚠️ 3.8B 需要极小 batch
    - google/gemma-3-1b-it           ✅
    - HuggingFaceTB/SmolLM2-360M-Instruct ✅ 最快
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch


# ============================================================
# 8. SFT 训练核心
# ============================================================

def train_sft(
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    data_path: str = "auto",
    output_dir: str = "checkpoints/sft",
    batch_size: int = 4,
    micro_batch_size: int = 1,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    max_seq_length: int = 1024,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    use_4bit: bool = True,
    bnb_4bit_compute_dtype: str = "float16",
    resume_from: Optional[str] = None,
    save_steps: int = 500,
    logging_steps: int = 10,
    max_samples: Optional[int] = None,
):
    """
    使用 QLoRA 进行指令微调

    技术栈：
    - 4-bit NF4 量化（bitsandbytes）→ 显存减少 4 倍
    - LoRA 低秩适配（peft）→ 仅训练 0.1-1% 参数
    - SFTTrainer（trl）→ 专门优化的 SFT 训练器

    ===== 显存估算（GTX 1080 8GB） =====
    | 模型           | 是否量化 | batch_size | 显存占用 |
    |---------------|---------|-----------|---------|
    | Qwen2.5-0.5B  | 4-bit   | 4         | ~4-5GB  |  ✅
    | Qwen2.5-1.5B  | 4-bit   | 1         | ~5-6GB  |  ✅
    | Phi-4-Mini    | 4-bit   | 1         | ~7-8GB  |  ⚠️ 临界
    | Gemma3-1B     | 4-bit   | 2         | ~4-5GB  |  ✅

    ===== 训练时间估算（GTX 1080） =====
    | 模型           | 数据量 | 时间   |
    |---------------|-------|--------|
    | Qwen2.5-0.5B  | 50K   | ~6h    |
    | Qwen2.5-0.5B  | 100K  | ~12h   |
    | Qwen2.5-1.5B  | 50K   | ~15h   |
    """
    print("=" * 60)
    print("nanoLLM — SFT 监督微调")
    print(f"基础模型: {base_model}")
    print(f"数据: {data_path}")
    print(f"显卡: {torch.cuda.get_device_name(0)} (显存: {torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB)")
    print("=" * 60)

    # ── 步骤 1: 加载 Tokenizer ──
    print("\n[1/6] 加载 Tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
        use_fast=True,
    )
    # 设置填充 token（部分模型没有 pad_token）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        # 如果模型没有 chat_template，使用 Qwen 格式
        tokenizer.chat_template = "{{ messages|to_json }}"

    # ── 步骤 2: 配置 4-bit 量化 ──
    print("[2/6] 配置 4-bit QLoRA 量化...")
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.float16 if bnb_4bit_compute_dtype == "float16" else torch.bfloat16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=use_4bit,
        bnb_4bit_quant_type="nf4",              # NormalFloat4 — QLoRA 的核心
        bnb_4bit_compute_dtype=compute_dtype,   # 计算时使用 fp16
        bnb_4bit_use_double_quant=True,          # 双重量化 — 额外省 0.5GB
    )

    # ── 步骤 3: 加载模型（4-bit 量化） ──
    print("[3/6] 加载 4-bit 量化模型...")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",                      # 自动分配到 GPU
        trust_remote_code=True,
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False               # 训练时关闭 KV cache
    model.config.pretraining_tp = 1

    # 输出模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_est = total_params * 0.001   # LoRA 通常训练 ~0.1%
    print(f"  基础模型参数量: {total_params/1e6:.0f}M")
    print(f"  QLoRA 训练参数量(预计): {trainable_params_est/1e6:.1f}M")
    print(f"  显存占用: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # ── 步骤 4: 配置 LoRA ──
    print("[4/6] 配置 LoRA 适配器...")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # 准备 k-bit 训练
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()  # 打印实际可训练参数

    # ── 步骤 5: 加载数据 ──
    print("[5/6] 加载训练数据...")

    if data_path == "auto":
        # 自动下载 UltraChat + Dolly
        data_path = download_sft_data("checkpoints/sft_data")
    elif data_path.startswith("hf:"):
        # HuggingFace 数据集
        data_path = download_hf_dataset(data_path[3:], "checkpoints/sft_data")

    # 加载数据集
    from datasets import load_dataset
    dataset = load_dataset("json", data_files=data_path, split="train")

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    print(f"  数据量: {len(dataset)} 条指令")
    print(f"  样本示例:")
    print(f"    instruction: {dataset[0].get('instruction', '')[:80]}...")
    print(f"    output: {dataset[0].get('output', '')[:80]}...")

    # 数据格式化函数
    def format_instruction(example):
        """将指令数据格式化为模型输入"""
        system = example.get("system", "")
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output = example.get("output", "")

        if input_text:
            prompt = f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n{instruction}\n{input_text}\n<|im_end|>\n<|im_start|>assistant\n"
        else:
            prompt = f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n{instruction}\n<|im_end|>\n<|im_start|>assistant\n"

        return {"text": prompt + output + "<|im_end|>"}

    dataset = dataset.map(format_instruction)

    # ── 步骤 6: 训练 ──
    print("[6/6] 开始 SFT 训练...")
    from trl import SFTTrainer
    from transformers import TrainingArguments

    # 计算训练步数
    effective_batch = micro_batch_size * max(1, batch_size // micro_batch_size)
    steps_per_epoch = len(dataset) // effective_batch
    total_steps = steps_per_epoch * num_epochs

    print(f"  Micro batch size: {micro_batch_size}")
    print(f"  Gradient accumulation: {batch_size // micro_batch_size}")
    print(f"  Effective batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Total steps: {total_steps}")
    print(f"  Learning rate: {learning_rate}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=micro_batch_size,
        gradient_accumulation_steps=batch_size // micro_batch_size if batch_size > micro_batch_size else 1,
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        fp16=True,                                  # GTX 1080 用 fp16
        bf16=False,                                 # Pascal 不支持 bf16
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=3,
        optim="adamw_hf",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=0.3,
        gradient_checkpointing=True,                 # 显存优化
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        max_seq_length=max_seq_length,
        dataset_text_field="text",
        packing=False,                               # 小 batch 不需要 packing
    )

    # 恢复训练
    if resume_from:
        print(f"  从 checkpoint 恢复: {resume_from}")
        trainer.train(resume_from_checkpoint=True)

    # 开始训练
    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start

    print(f"\n训练完成！用时: {elapsed/3600:.1f}h")

    # 保存最终模型
    final_path = os.path.join(output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"模型已保存至: {final_path}")

    # 保存完整权重（合并 LoRA）
    print("\n合并 LoRA 权重...")
    merged_path = os.path.join(output_dir, "merged")
    merge_lora_weights(final_path, merged_path)

    return final_path


# ============================================================
# 数据下载
# ============================================================

def download_sft_data(output_dir: str = "checkpoints/sft_data") -> str:
    """
    下载并合并 SFT 数据集

    数据源（按质量排序）：
    1. Dolly 15K   — 人工标注，最干净（必选）
    2. LIMA 1K     — 极少量但极高品质（必选）
    3. UltraChat 200K — GPT-4 生成的多轮对话（推荐）
    4. ShareGPT 子集 — 真实用户对话

    输出格式（JSONL 每行一个）:
    {"instruction": "...", "output": "...", "system": "..."}
    """
    import json

    os.makedirs(output_dir, exist_ok=True)
    all_data = []
    total = 0

    # ── Dataset 1: Dolly 15K（人工标注）──
    print("\n下载 Dolly 15K...")
    from datasets import load_dataset
    try:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        for item in ds:
            all_data.append({
                "instruction": item["instruction"],
                "input": item.get("context", ""),
                "output": item["response"],
                "system": "你是一个有帮助的助理。请提供准确和有用的回答。",
            })
        total += len(ds)
        print(f"  ✓ {len(ds)} 条")
    except Exception as e:
        print(f"  ✗ 下载失败: {e}")

    # ── Dataset 2: LIMA 1K（高品质）──
    print("下载 LIMA...")
    try:
        ds = load_dataset("GAIR/lima", split="train")
        for item in ds:
            conv = item["conversations"]
            if len(conv) >= 2:
                all_data.append({
                    "instruction": conv[0],
                    "output": conv[1],
                    "system": "",
                    "input": "",
                })
        total += len(ds)
        print(f"  ✓ {len(ds)} 条")
    except Exception as e:
        print(f"  ✗ 下载失败: {e}")

    # ── Dataset 3: UltraChat 子集（GPT-4 多轮）──
    print("下载 UltraChat (200K 子集)...")
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
        for i, item in enumerate(ds):
            if i >= 50000:
                break
            messages = item.get("messages", [])
            # 提取第一个 user-assistant 对
            user_msg = ""
            asst_msg = ""
            for m in messages:
                if m["role"] == "user" and not user_msg:
                    user_msg = m["content"]
                elif m["role"] == "assistant" and user_msg and not asst_msg:
                    asst_msg = m["content"]
                    break
            if user_msg and asst_msg:
                all_data.append({
                    "instruction": user_msg,
                    "output": asst_msg,
                    "system": "",
                    "input": "",
                })
        print(f"  ✓ {min(50000, len(ds))} 条")
    except Exception as e:
        print(f"  ✗ 下载失败: {e}")

    # ── 保存合并数据 ──
    output_path = os.path.join(output_dir, "sft_data.jsonl")
    with open(output_path, "w") as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n总计: {len(all_data)} 条指令")
    print(f"保存至: {output_path}")
    return output_path


def download_hf_dataset(dataset_name: str, output_dir: str) -> str:
    """
    从 HuggingFace 下载数据集（通用接口）

    用法: sft_train.py --data-path hf:databricks/databricks-dolly-15k
    """
    import json
    from datasets import load_dataset

    os.makedirs(output_dir, exist_ok=True)

    ds = load_dataset(dataset_name, split="train")
    output_path = os.path.join(output_dir, f"{dataset_name.replace('/', '_')}.jsonl")

    with open(output_path, "w") as f:
        for item in ds:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"下载 {dataset_name}: {len(ds)} 条 → {output_path}")
    return output_path


# ============================================================
# LoRA 权重合并
# ============================================================

def merge_lora_weights(lora_path: str, output_path: str):
    """
    将 LoRA 适配器合并到基础模型，导出完整权重

    合并后可用于:
    - 直接推理（无需 peft）
    - 转换为 GGUF 格式（llama.cpp）
    - AWQ 量化（vLLM）
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch

    os.makedirs(output_path, exist_ok=True)

    print(f"合并 LoRA 权重:")
    print(f"  来源: {lora_path}")
    print(f"  目标: {output_path}")

    # 加载基础模型（从 LoRA checkpoint 的配置中读取）
    base_model_path = None
    trainer_state = os.path.join(os.path.dirname(lora_path), "training_args.bin")
    # 通常我们从 SFTTrainer 的 final 目录加载

    # 加载 LoRA 模型
    tokenizer = AutoTokenizer.from_pretrained(lora_path)
    model = AutoModelForCausalLM.from_pretrained(
        lora_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # 检查是否包含 LoRA 权重
    if hasattr(model, "peft_config"):
        # 需要先加载基础模型再合并
        base_model = AutoModelForCausalLM.from_pretrained(
            model.peft_config.base_model_name_or_path,
            torch_dtype=torch.float16,
        )
        peft_model = PeftModel.from_pretrained(base_model, lora_path)
        merged_model = peft_model.merge_and_unload()
    else:
        merged_model = model

    # 保存
    merged_model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    print(f"  保存完成: {output_path}")


# ============================================================
# 推理测试
# ============================================================

def test_model(model_path: str, prompt: str = "你是谁？", max_new_tokens: int = 256):
    """测试训练好的模型"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    messages = [
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"\n用户: {prompt}")
    print(f"模型: {response}")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="nanoLLM SFT 监督微调")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "download-data", "export", "test"],
                        help="运行模式")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                        help="基础模型")
    parser.add_argument("--data-path", type=str, default="auto",
                        help="数据路径 (auto=自动下载 | hf:dataset_name | local.jsonl)")
    parser.add_argument("--output-dir", type=str, default="checkpoints/sft",
                        help="输出目录")
    parser.add_argument("--lora-path", type=str, default="checkpoints/sft/final",
                        help="LoRA 权重路径（export 模式）")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="有效 batch size")
    parser.add_argument("--micro-batch-size", type=int, default=1,
                        help="每步 batch size（受显存限制）")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="学习率")
    parser.add_argument("--epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--max-seq-len", type=int, default=1024,
                        help="最大序列长度")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最大训练样本数")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="恢复训练的 checkpoint 路径")
    parser.add_argument("--lora-r", type=int, default=16,
                        help="LoRA 秩")
    parser.add_argument("--prompt", type=str, default="你是谁？请自我介绍一下。",
                        help="测试 prompt")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "full":
        train_sft(
            base_model=args.base_model,
            data_path=args.data_path,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            num_epochs=args.epochs,
            learning_rate=args.lr,
            max_seq_length=args.max_seq_len,
            lora_r=args.lora_r,
            resume_from=args.resume_from,
            max_samples=args.max_samples,
        )

    elif args.mode == "download-data":
        download_sft_data(args.output_dir)

    elif args.mode == "export":
        merge_lora_weights(args.lora_path, os.path.join(args.output_dir, "merged"))

    elif args.mode == "test":
        model_path = args.lora_path if os.path.exists(args.lora_path) else args.output_dir
        test_model(model_path, args.prompt)


if __name__ == "__main__":
    main()
