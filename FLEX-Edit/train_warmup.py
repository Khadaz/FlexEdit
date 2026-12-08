#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Molecular warmup with a SMILES-aware Qwen tokenizer."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from dataset.warmup_dataset import (
    SMILES_EXTS,
    TEXT_EXTS,
    WarmupManifestMixDataset,
    WarmupPackedDataset,
    WarmupPadCollator,
    list_warmup_files,
)
from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
from utils.model_utils import (
    SplitEmbedding,
    SplitLMHead,
    build_optimizer_for_split,
    install_split_embeddings,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_tokenizer(tokenizer_dir: str):
    tok = SmilesAwareTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.tok.add_special_tokens({"pad_token": "<PAD>"})
        tok.pad_token_id = tok.tok.pad_token_id
    tok.padding_side = "right"
    return tok


def infer_original_vocab_size(
    tokenizer_dir: str,
    explicit: int | None,
    tokenizer_len: int,
    model_vocab: int,
    model_path: str | None = None,
) -> tuple[int, str]:
    """Infer the frozen legacy vocab boundary for molecular token expansion.

    Qwen checkpoints may have more embedding rows than the old tokenizer length
    because embeddings were padded. Molecular tokens can occupy those padded ids,
    so the split boundary should come from the old tokenizer length, not from the
    current model embedding row count.
    """
    if explicit is not None:
        return int(explicit), "argument"

    model_dir = Path(model_path or "")
    init_report = model_dir / "embedding_init_report.json"
    if not init_report.exists():
        init_report = model_dir / "v6_embedding_init_report.json"
    if init_report.exists():
        try:
            payload = json.loads(init_report.read_text(encoding="utf-8"))
            init_start_id = int(payload.get("init_start_id") or 0)
            if 0 < init_start_id <= tokenizer_len and init_start_id <= model_vocab:
                return init_start_id, str(init_report)
        except Exception as exc:
            print(f"[vocab][warning] failed to read {init_report}: {exc}")

    tokenizer_path = Path(tokenizer_dir)
    summary_path = tokenizer_path / "tokenizer_build_summary.json"
    if not summary_path.exists():
        summary_path = tokenizer_path / "tokenizer_v6_build_summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            old_vocab_size = int(payload.get("old_vocab_size") or 0)
            if 0 < old_vocab_size <= tokenizer_len:
                return old_vocab_size, str(summary_path)
        except Exception as exc:
            print(f"[vocab][warning] failed to read {summary_path}: {exc}")
    return min(int(model_vocab), int(tokenizer_len)), "model_vocab_fallback"


def _find_transformer_layers(model: torch.nn.Module):
    base = getattr(model, "model", None) or getattr(model, "transformer", None) or model
    for attr in ["layers", "h", "encoder_layers", "transformer_blocks"]:
        if hasattr(base, attr):
            layers = getattr(base, attr)
            if hasattr(layers, "__len__"):
                return base, layers
    return base, None


def freeze_for_warmup(model: torch.nn.Module, train_last_n_layers: int = 4) -> dict[str, Any]:
    """Freeze legacy weights and train new token tables plus final layers.

    The embedding split keeps old input embeddings and old lm_head rows frozen while
    training newly added token rows plus the final transformer layers.
    """
    for p in model.parameters():
        p.requires_grad = False

    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    info = {
        "input_embedding_class": type(in_emb).__name__,
        "output_embedding_class": type(out_emb).__name__,
        "unfroze_split_embedding_new_emb": False,
        "unfroze_split_lm_head_new_head": False,
        "split_lm_head_preserves_old_head": False,
        "unfroze_last_layers": 0,
        "unfroze_final_norm": False,
    }
    if isinstance(in_emb, SplitEmbedding):
        for p in in_emb.new_emb.parameters():
            p.requires_grad = True
        info["unfroze_split_embedding_new_emb"] = True
    else:
        for p in in_emb.parameters():
            p.requires_grad = True

    if isinstance(out_emb, SplitLMHead):
        info["split_lm_head_preserves_old_head"] = hasattr(out_emb, "old_head")
        if hasattr(out_emb, "new_head"):
            for p in out_emb.new_head.parameters():
                p.requires_grad = True
            info["unfroze_split_lm_head_new_head"] = True
        if getattr(out_emb, "bias", None) is not None:
            out_emb.bias.requires_grad = True
    elif out_emb is not None and out_emb is not in_emb:
        # Fallback for non-split models: train output head if it is not tied.
        try:
            if out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
                for p in out_emb.parameters():
                    p.requires_grad = True
        except Exception:
            pass

    base, layers = _find_transformer_layers(model)
    if layers is not None:
        n_total = len(layers)
        n_train = min(train_last_n_layers, n_total)
        for i in range(n_total - n_train, n_total):
            for p in layers[i].parameters():
                p.requires_grad = True
        info["unfroze_last_layers"] = n_train

    for attr in ["norm", "ln_f", "final_layer_norm"]:
        if hasattr(base, attr):
            for p in getattr(base, attr).parameters():
                p.requires_grad = True
            info["unfroze_final_norm"] = True

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["total_params"] = int(total)
    info["trainable_params"] = int(trainable)
    info["trainable_ratio"] = float(trainable / total) if total else 0.0
    info["trainable_names_sample"] = [n for n, p in model.named_parameters() if p.requires_grad][:80]
    print(f"[Warmup] total={total/1e6:.2f}M trainable={trainable/1e6:.2f}M ({100*info['trainable_ratio']:.2f}%)")
    return info


def build_dataset(args, tok):
    if args.mix_manifest:
        train_ds = WarmupManifestMixDataset(
            mix_manifest=args.mix_manifest,
            tokenizer=tok,
            max_len=args.max_len,
            split=args.split,
            include_unknown_split=args.include_unknown_split,
            text_key=args.text_key,
            smiles_key=args.smiles_key,
            csv_chunksize=args.csv_chunksize,
            seed=args.seed,
            shuffle_buffer_size=args.shuffle_buffer_size,
            mask_after_eos_k=args.mask_after_eos_k,
        )
        return train_ds, train_ds.manifest_summary

    smiles_files = list_warmup_files(args.smiles_train_dir or args.train_dir, SMILES_EXTS)
    text_files = list_warmup_files(args.text_train_dir, TEXT_EXTS)
    if not smiles_files:
        raise ValueError("No SMILES files found")
    if not text_files:
        raise ValueError("No text files found; provide --text_train_dir or use --mix_manifest")
    train_ds = WarmupPackedDataset(
        smiles_files=smiles_files,
        text_files=text_files,
        tokenizer=tok,
        max_len=args.max_len,
        split=args.split,
        include_unknown_split=args.include_unknown_split,
        smiles_token_ratio=args.smiles_token_ratio,
        text_key=args.text_key,
        smiles_key=args.smiles_key,
        csv_chunksize=args.csv_chunksize,
        seed=args.seed,
        mask_after_eos_k=args.mask_after_eos_k,
        mask_cross_domain_only=args.mask_cross_domain_only,
    )
    return train_ds, {"smiles_files": smiles_files, "text_files": text_files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run molecular warmup with a mix manifest or raw SMILES and text files.")
    parser.add_argument("--tokenizer_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--mix_manifest", "--train_mix_manifest", default=None, help="Warmup mix manifest. If set, this overrides raw directory inputs.")
    parser.add_argument("--train_dir", default=None, help="Fallback SMILES train directory")
    parser.add_argument("--smiles_train_dir", default=None)
    parser.add_argument("--text_train_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="train")
    parser.add_argument("--include_unknown_split", action="store_true", default=True)
    parser.add_argument("--exclude_unknown_split", action="store_false", dest="include_unknown_split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--smiles_token_ratio", type=float, default=0.7)
    parser.add_argument("--text_key", default="text")
    parser.add_argument("--smiles_key", default="smiles")
    parser.add_argument("--csv_chunksize", type=int, default=20000)
    parser.add_argument("--shuffle_buffer_size", type=int, default=4096, help="Streaming shuffle buffer for materialized response-only JSONL tasks.")
    parser.add_argument("--mask_after_eos_k", type=int, default=16)
    parser.add_argument("--mask_cross_domain_only", action="store_true", default=True)
    parser.add_argument("--no_mask_cross_domain_only", action="store_false", dest="mask_cross_domain_only")
    parser.add_argument("--freeze_strategy", choices=["partial", "none"], default="partial")
    parser.add_argument("--train_last_n_layers", type=int, default=4)
    parser.add_argument("--original_vocab_size", type=int, default=None, help="Frozen legacy tokenizer boundary. Defaults to tokenizer_build_summary.old_vocab_size when available.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--deepspeed_path", default="config/deepspeed.json")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    args = parser.parse_args()

    seed_all(args.seed)
    tok = load_tokenizer(args.tokenizer_dir)
    train_ds, data_manifest = build_dataset(args, tok)
    collator = WarmupPadCollator(pad_id=tok.pad_token_id, pad_to_length=args.max_len)

    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16 if args.bf16 else None, low_cpu_mem_usage=True)
    model_vocab = model.get_input_embeddings().weight.size(0)
    new_vocab = len(tok)
    original_vocab_size, original_vocab_source = infer_original_vocab_size(
        args.tokenizer_dir,
        args.original_vocab_size,
        tokenizer_len=new_vocab,
        model_vocab=model_vocab,
        model_path=args.model_path,
    )
    if original_vocab_size > model_vocab:
        raise ValueError(f"original_vocab_size {original_vocab_size} > model vocab {model_vocab}")
    if new_vocab < original_vocab_size:
        raise ValueError(f"tokenizer vocab {new_vocab} < original vocab boundary {original_vocab_size}")
    split_installed = False
    if new_vocab > original_vocab_size:
        model = install_split_embeddings(
            model,
            tokenizer_len=new_vocab,
            original_vocab_size=original_vocab_size,
        )
        split_installed = True
    elif new_vocab != model_vocab:
        model.resize_token_embeddings(new_vocab)
    model.config.pad_token_id = tok.pad_token_id
    model.config.vocab_size = new_vocab

    if args.freeze_strategy == "partial":
        freeze_info = freeze_for_warmup(model, args.train_last_n_layers)
    else:
        for p in model.parameters():
            p.requires_grad = True
        freeze_info = {"freeze_strategy": "none", "trainable_params": int(sum(p.numel() for p in model.parameters()))}
    if args.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    optimizer = build_optimizer_for_split(model, lr=args.lr, weight_decay=args.weight_decay) if split_installed else torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    write_json(
        Path(args.output_dir) / "training_config.json",
        {
            **vars(args),
            "model_vocab": int(model_vocab),
            "new_vocab": int(new_vocab),
            "original_vocab_size": int(original_vocab_size),
            "original_vocab_source": original_vocab_source,
            "split_installed": split_installed,
            "freeze_info": freeze_info,
            "data_manifest": data_manifest,
        },
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        logging_dir=args.log_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit if args.save_total_limit and args.save_total_limit > 0 else None,
        eval_strategy="no",
        deepspeed=args.deepspeed_path,
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        report_to=args.report_to,
        dataloader_num_workers=args.dataloader_num_workers,
        accelerator_config={"dispatch_batches": False},
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, data_collator=collator, optimizers=(optimizer, None), tokenizer=tok)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tok.save_pretrained(os.path.join(args.output_dir, "final_tok"))


if __name__ == "__main__":
    main()
