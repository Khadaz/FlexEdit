#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Response-only supervised fine-tuning for molecular editing."""

from __future__ import annotations

import argparse
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from dataset.sft_dataset import ChemEditSFTDataset, PadCollator
from utils.train_io import (
    load_tokenizer,
    parse_target_modules,
    resize_model_embeddings_if_needed,
    resolve_jsonl_files,
    save_training_config,
)


def build_model(args, tok):
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16 if args.bf16 else None, low_cpu_mem_usage=True)
    resized = resize_model_embeddings_if_needed(model, tok)
    model.config.pad_token_id = tok.pad_token_id
    if resized:
        print(f"[vocab] resized model embeddings to tokenizer length {len(tok)}")
        if not args.lora_modules_to_save:
            print("[vocab][warning] New token embeddings were resized but plain LoRA will not train/save embeddings. Prefer a warmup checkpoint with trained molecular token embeddings, or pass --lora_modules_to_save embed_tokens,lm_head for a warmup run.")
    modules_to_save = parse_target_modules(args.lora_modules_to_save) if args.lora_modules_to_save else None
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=parse_target_modules(args.lora_target_modules),
        modules_to_save=modules_to_save,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FLEX-Edit with LoRA SFT.")
    parser.add_argument("--tokenizer_dir", default=None)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--valid_file", default=None)
    parser.add_argument("--train_dir", default=None)
    parser.add_argument("--valid_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--lora_modules_to_save", default="", help="Optional PEFT modules_to_save, e.g. embed_tokens,lm_head when training newly resized token embeddings.")
    parser.add_argument("--prompt_template", choices=["legacy", "plain", "qwen_chat"], default="qwen_chat")
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--add_bos", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--deepspeed_path", default="config/deepspeed.json")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--resume_from_checkpoint", default=None, help="Resume Trainer state from a checkpoint directory.")
    args = parser.parse_args()

    args.tokenizer_dir = args.tokenizer_dir or args.model_path
    tok = load_tokenizer(args.tokenizer_dir)
    train_files = resolve_jsonl_files(args.train_file, args.train_dir)
    valid_files = resolve_jsonl_files(args.valid_file, args.valid_dir) if (args.valid_file or args.valid_dir) else []
    train_ds = ChemEditSFTDataset(
        train_files,
        tok,
        max_len=args.max_len,
        prompt_template=args.prompt_template,
        add_bos=args.add_bos,
        system_prompt=args.system_prompt,
    )
    valid_ds = (
        ChemEditSFTDataset(
            valid_files,
            tok,
            max_len=args.max_len,
            prompt_template=args.prompt_template,
            add_bos=args.add_bos,
            system_prompt=args.system_prompt,
        )
        if valid_files
        else None
    )
    model = build_model(args, tok)
    collator = PadCollator(pad_id=tok.pad_token_id)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        logging_dir=args.log_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if valid_ds is not None else "no",
        eval_steps=args.eval_steps,
        deepspeed=args.deepspeed_path,
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        report_to=args.report_to,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=collator, tokenizer=tok)
    save_training_config(args.output_dir, args, {"train_files": train_files, "valid_files": valid_files, "train_dataset_stats": train_ds.stats, "valid_dataset_stats": getattr(valid_ds, "stats", None)})
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(os.path.join(args.output_dir, "final_adapter"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))


if __name__ == "__main__":
    main()
