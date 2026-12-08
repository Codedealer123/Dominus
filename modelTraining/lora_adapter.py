#!/usr/bin/env python3
"""
qlora_adapter_maker.py

Trains a QLoRA adapter on instruction-tuning data and merges it into the
base model, ready for GGUF conversion / Q4_K_M quantization via llama.cpp.

Expected JSONL format (one object per line):
    {"instruction": "...", "input": "...", "output": "..."}

Usage:
    python qlora_adapter_maker.py \
        --base_model mistralai/Mistral-7B-v0.1 \
        --data data.jsonl \
        --output_dir ./qlora-out \
        --epochs 3

After training, the merged fp16 model is saved to <output_dir>/merged.
Convert that to Q4_K_M with llama.cpp:

    python convert_hf_to_gguf.py <output_dir>/merged --outfile model-f16.gguf
    ./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M

Requirements:
    pip install torch transformers peft bitsandbytes accelerate datasets trl
"""

import argparse
import json
import os
import sys

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)
from trl import SFTTrainer, SFTConfig


PROMPT_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

PROMPT_TEMPLATE_NO_INPUT = """### Instruction:
{instruction}

### Response:
{output}"""


def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Skipping malformed line {line_no}: {e}", file=sys.stderr)
                continue
            if "instruction" not in obj or "output" not in obj:
                print(f"Skipping line {line_no}: missing required fields", file=sys.stderr)
                continue
            examples.append(
                {
                    "instruction": obj.get("instruction", "").strip(),
                    "input": obj.get("input", "").strip(),
                    "output": obj.get("output", "").strip(),
                }
            )
    if not examples:
        raise ValueError(f"No valid examples found in {path}")
    return examples


def format_example(example, eos_token):
    if example["input"]:
        text = PROMPT_TEMPLATE.format(
            instruction=example["instruction"],
            input=example["input"],
            output=example["output"],
        )
    else:
        text = PROMPT_TEMPLATE_NO_INPUT.format(
            instruction=example["instruction"],
            output=example["output"],
        )
    return text + eos_token


def build_dataset(path, tokenizer):
    examples = load_jsonl(path)
    texts = [format_example(ex, tokenizer.eos_token) for ex in examples]
    return Dataset.from_dict({"text": texts})


def parse_args():
    p = argparse.ArgumentParser(description="Train a QLoRA adapter for later Q4_K_M GGUF export.")
    p.add_argument("--base_model", required=True, help="HF model id or local path, e.g. mistralai/Mistral-7B-v0.1")
    p.add_argument("--data", required=True, help="Path to training JSONL file")
    p.add_argument("--output_dir", default="./qlora-out", help="Where to save adapter + merged model")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        help="Module names to attach LoRA to (depends on model architecture)",
    )
    p.add_argument("--no_merge", action="store_true", help="Skip merging adapter into base model after training")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading base model in 4-bit: {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset: {args.data}")
    dataset = build_dataset(args.data, tokenizer)
    print(f"Loaded {len(dataset)} examples")

    adapter_dir = os.path.join(args.output_dir, "adapter")

    sft_config = SFTConfig(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_length=args.max_seq_len,
        dataset_text_field="text",
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapter to {adapter_dir}")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    if args.no_merge:
        print("Done (adapter only, --no_merge set).")
        return

    print("Merging adapter into base model for GGUF export...")
    # Reload base model in full precision (not 4-bit) for a clean merge
    del model
    torch.cuda.empty_cache()

    base_model_fp = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16,
        device_map="cpu",
    )
    merged = PeftModel.from_pretrained(base_model_fp, adapter_dir)
    merged = merged.merge_and_unload()

    merged_dir = os.path.join(args.output_dir, "merged")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    print(f"Merged fp16 model saved to: {merged_dir}")
    print("\nNext steps to get a Q4_K_M .gguf:")
    print(f"  python convert_hf_to_gguf.py {merged_dir} --outfile model-f16.gguf")
    print("  ./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M")


if __name__ == "__main__":
    main()