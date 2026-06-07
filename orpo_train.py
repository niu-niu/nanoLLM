#!/usr/bin/env python3
"""
nanoLLM — ORPO 偏好对齐训练脚本

============================================================
为什么用 ORPO 而不是 DPO？
============================================================
ORPO 不需要 reference model（参考模型），这意味着:
- 显存减少 ~50%（不需要同时加载两个模型）
- 速度提升 ~2x（只需要一次前向）
- 代码更简单

ORPO 在 SFT 阶段同时做偏好对齐:
    Loss = NLL_loss(chosen) + λ * ORPO_loss(chosen, rejected)
    其中 ORPO_loss = -log(σ(log_odds(chosen) - log_odds(rejected)))

============================================================
用法
============================================================

    # 1. 在 SFT 之后的模型上做 ORPO 对齐
    python orpo_train.py \
        --base-model checkpoints/sft/merged \
        --output-dir checkpoints/orpo

    # 2. 从原始模型直接做 ORPO（单阶段对齐）
    python orpo_train.py \
        --base-model Qwen/Qwen2.5-0.5B-Instruct \
        --output-dir checkpoints/orpo \
        --max-samples 10000
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

import torch


def download_preference_data(output_dir: str, max_samples: Optional[int] = None) -> str:
    """
    下载偏好对齐数据（UltraFeedback）

    ORPO 需要 chosen/rejected 配对数据。
    UltraFeedback 是 64K GPT-4 标注的偏好数据，最适合 ORPO 训练。
    """
    from datasets import load_dataset

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "preference_data.jsonl")

    print("\n下载 UltraFeedback 偏好数据...")
    try:
        ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_sft")
        count = 0
        with open(output_path, "w") as f:
            for item in ds:
                if max_samples and count >= max_samples:
                    break
                messages = item.get("messages", [])
                chosen = item.get("chosen", [])
                rejected = item.get("rejected", [])

                # 提取 chosen 和 rejected 的文本
                chosen_text = ""
                rejected_text = ""
                for m in chosen:
                    if m["role"] == "assistant":
                        chosen_text = m["content"]
                        break
                for m in rejected:
                    if m["role"] == "assistant":
                        rejected_text = m["content"]
                        break

                # 提取 user prompt
                user_prompt = ""
                for m in messages:
                    if m["role"] == "user":
                        user_prompt = m["content"]
                        break

                if chosen_text and rejected_text and user_prompt:
                    f.write(json.dumps({
                        "instruction": user_prompt,
                        "chosen": chosen_text,
                        "rejected": rejected_text,
                        "system": "你是一个有帮助的助手。",
                    }, ensure_ascii=False) + "\n")
                    count += 1

        print(f"  ✓ {count} 条偏好数据")
    except Exception as e:
        print(f"  ✗ UltraFeedback 下载失败: {e}")
        # 回退到 HH-RLHF
        print("  回退到 Anthropic HH-RLHF...")
        try:
            ds = load_dataset("Anthropic/hh-rlhf", split="train")
            count = 0
            with open(output_path, "w") as f:
                for item in ds:
                    if max_samples and count >= max_samples:
                        break
                    f.write(json.dumps({
                        "instruction": item["chosen"][:200],
                        "chosen": item["chosen"],
                        "rejected": item["rejected"],
                    }, ensure_ascii=False) + "\n")
                    count += 1
            print(f"  ✓ {count} 条 HH-RLHF 数据")
        except Exception as e2:
            print(f"  ✗ HH-RLHF 下载也失败: {e2}")
            return ""

    return output_path


def train_orpo(
    base_model: str = "checkpoints/sft/merged",
    data_path: str = "auto",
    output_dir: str = "checkpoints/orpo",
    batch_size: int = 4,
    micro_batch_size: int = 1,
    num_epochs: int = 1,
    learning_rate: float = 1e-5,
    max_seq_length: int = 1024,
    lora_r: int = 8,
    beta: float = 0.1,
    max_samples: Optional[int] = None,
):
    """
    ORPO 训练

    ORPO（Odds Ratio Preference Optimization）是 2024 年的新方法，
    在 SFT 的基础上加入偏好损失，单阶段完成指令微调+对齐。

    优势（针对单 GPU）：
    1. 不需要 reference model → 显存省 50%
    2. 不需要 reward model → 代码简单
    3. 单阶段训练 → 时间减半
    """
    print("=" * 60)
    print("nanoLLM — ORPO 偏好对齐")
    print(f"基础模型: {base_model}")
    print(f"数据: {data_path}")
    if torch.cuda.is_available():
        print(f"显卡: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_mem/1e9:.1f}GB)")
    print("=" * 60)

    # ── 1. Tokenizer ──
    print("\n[1/5] 加载 Tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 2. 4-bit 量化 ──
    print("[2/5] 配置 4-bit 量化...")
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # ── 3. 模型 ──
    print("[3/5] 加载模型...")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    # ── 4. LoRA ──
    print("[4/5] 配置 LoRA...")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── 5. 数据 ──
    print("[5/5] 加载偏好数据...")
    if data_path == "auto":
        data_path = download_preference_data(os.path.join(output_dir, "data"), max_samples)

    if not data_path or not os.path.exists(data_path):
        print("错误: 没有可用数据")
        return

    from datasets import load_dataset
    dataset = load_dataset("json", data_files=data_path, split="train")
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    print(f"  数据量: {len(dataset)} 条偏好对")

    # 格式化 ORPO 数据
    def format_orpo(example):
        system = example.get("system", "")
        instruction = example.get("instruction", "")

        prompt = f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n{instruction}\n<|im_end|>\n<|im_start|>assistant\n"

        return {
            "prompt": prompt,
            "chosen": example["chosen"],
            "rejected": example["rejected"],
        }

    dataset = dataset.map(format_orpo)

    # ── 训练 ──
    print("\n开始 ORPO 训练...")
    from trl import ORPOTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=micro_batch_size,
        gradient_accumulation_steps=batch_size // micro_batch_size if batch_size > micro_batch_size else 1,
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        fp16=True,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        optim="adamw_hf",
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = ORPOTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        max_length=max_seq_length,
        max_prompt_length=max_seq_length // 2,
        beta=beta,
    )

    t_start = time.time()
    trainer.train()
    elapsed = time.time() - t_start
    print(f"\nORPO 训练完成！用时: {elapsed/3600:.1f}h")

    # 保存
    final_path = os.path.join(output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"对齐模型已保存至: {final_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="nanoLLM ORPO 偏好对齐")
    parser.add_argument("--base-model", type=str, default="checkpoints/sft/merged",
                        help="基础模型路径")
    parser.add_argument("--data-path", type=str, default="auto",
                        help="偏好数据路径")
    parser.add_argument("--output-dir", type=str, default="checkpoints/orpo",
                        help="输出目录")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1,
                        help="ORPO beta 参数")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_orpo(
        base_model=args.base_model,
        data_path=args.data_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        max_samples=args.max_samples,
        lora_r=args.lora_r,
    )
