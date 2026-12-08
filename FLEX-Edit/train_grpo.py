#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Online GRPO training for FLEX-Edit."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM

from dataset.grpo_dataset import ChemEditGRPODataset, GRPOPromptCollator
from utils.chem_edit_parser import parse_generated_smiles
from utils.reward import (
    add_reward_args,
    compute_edit_reward,
    explicit_arg_names_from_argv,
    reward_config_from_args,
)
from utils.chem_edit_external_metrics import scaffold_to_smiles
from utils.train_io import load_tokenizer, parse_target_modules, resize_model_embeddings_if_needed, save_training_config, set_generation_padding_left, write_json


def sequence_logp(model, input_ids, attention_mask, labels, reduction: str = "mean") -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels.ne(-100) & attention_mask[:, 1:].ne(0)
    safe_labels = shift_labels.masked_fill(~valid, 0)
    token_logp = F.log_softmax(logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    seq = (token_logp * valid.float()).sum(dim=-1)
    if reduction == "mean":
        seq = seq / valid.float().sum(dim=-1).clamp_min(1.0)
    return seq


def _load_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        import yaml

        data = yaml.safe_load(text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError("GRPO configuration must be a mapping.")
    flat = dict(data)
    if "base_model" in flat and "model_path" not in flat:
        flat["model_path"] = flat["base_model"]
    legacy_reward = flat.pop("reward_version", "external_hit")
    reward = str(flat.get("reward", legacy_reward)).lower()
    if reward not in {"external_hit", "reward_v3", "v3", "reward_v3_external_hit", "v3_external_hit"}:
        raise ValueError(f"Unsupported FLEX-Edit reward: {reward}")
    for section in ("reward_v3", "reward_v3_external_hit", "reward_v3_external_hit_override", "reward_config"):
        overrides = flat.pop(section, None)
        if isinstance(overrides, dict):
            flat.update(overrides)
    legacy_deepspeed = Path("config/deepspeed_step2.json")
    if flat.get("deepspeed_path") == str(legacy_deepspeed) and not legacy_deepspeed.is_file():
        flat["deepspeed_path"] = "config/deepspeed.json"
    flat["reward"] = "external_hit"
    return flat


def build_model(args, tok):
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16 if args.bf16 else None, low_cpu_mem_usage=True)
    resized = resize_model_embeddings_if_needed(model, tok)
    model.config.pad_token_id = tok.pad_token_id
    if resized:
        print(f"[vocab] resized model embeddings to tokenizer length {len(tok)}")
        if not args.lora_modules_to_save:
            print("[vocab][warning] New token embeddings were resized but plain LoRA will not train/save embeddings. Prefer a molecular warmup or SFT checkpoint with trained molecular token embeddings, or pass --lora_modules_to_save embed_tokens,lm_head for a warmup run.")
    if args.adapter_path:
        model = PeftModel.from_pretrained(
            model,
            args.adapter_path,
            is_trainable=True,
            torch_device="cpu",
        )
    else:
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


def all_reduce_bool(flag: bool, device: torch.device) -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.long, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def infer_global_step_from_tag(tag: str | None) -> int:
    if not tag:
        return 0
    text = str(tag)
    if text.startswith("step_"):
        text = text[len("step_") :]
    try:
        return int(text)
    except ValueError:
        return 0


def reward_objectives_from_meta(meta: dict[str, Any], field: str) -> list[dict[str, Any]]:
    field = str(field or "reward_objectives")
    value = meta.get(field)
    if isinstance(value, list):
        return value
    if field != "reward_objectives":
        fallback = meta.get("reward_objectives")
        if isinstance(fallback, list):
            return fallback
    fallback = meta.get("objectives")
    return fallback if isinstance(fallback, list) else []


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    config_defaults = _load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Train the FLEX-Edit policy with online GRPO.", parents=[pre])
    parser.add_argument("--tokenizer_dir", default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--adapter_path", default=None, help="Optional existing LoRA adapter to continue training.")
    parser.add_argument("--train_file", default="inputs/grpo/train.jsonl")
    parser.add_argument("--valid_file", default=None)
    parser.add_argument("--prop_scales_json", default="config/property_scales.json")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--log_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_prompt_len", type=int, default=900)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--grpo_logprob_reduction", choices=["mean", "sum"], default="mean")
    parser.add_argument("--bad_reward_threshold", type=float, default=-2.0)
    parser.add_argument("--bad_frac_skip_threshold", type=float, default=1.01)
    parser.add_argument("--enable_recovery", action="store_true")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="Optional DeepSpeed checkpoint root directory to resume from, usually the same as output_dir.",
    )
    parser.add_argument(
        "--resume_tag",
        default=None,
        help="DeepSpeed checkpoint tag to resume from, e.g. step_500.",
    )
    parser.add_argument(
        "--resume_global_step",
        type=int,
        default=-1,
        help="Global step to continue logging/saving from. Defaults to inferred value from --resume_tag.",
    )
    parser.add_argument("--deepspeed_path", default="config/deepspeed.json")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no_bf16", action="store_false", dest="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--lora_modules_to_save", default="", help="Optional PEFT modules_to_save, e.g. embed_tokens,lm_head for newly resized token embeddings.")
    parser.add_argument("--prompt_template", choices=["legacy", "plain", "qwen_chat"], default="qwen_chat")
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--add_bos", action="store_true", default=False)
    parser.add_argument("--reward", choices=["external_hit"], default="external_hit")
    parser.add_argument(
        "--reward_objective_field",
        choices=["objectives", "reward_objectives"],
        default="reward_objectives",
        help="Record field used for reward objectives.",
    )
    parser.add_argument(
        "--reward_no_mode",
        action="store_true",
        help=(
            "Ablation mode: ignore per-record constraint_mode during reward "
            "computation and score all samples as no_scaffold/property-first. "
            "Record metadata is kept unchanged for dataset/eval grouping."
        ),
    )
    parser.add_argument("--dry_run", action="store_true", help="Load tokenizer/dataset/config summary, then exit before model/DeepSpeed.")
    add_reward_args(parser)
    parser.set_defaults(**config_defaults)
    args = parser.parse_args()

    for required_name in ["model_path", "output_dir", "log_dir"]:
        if not getattr(args, required_name):
            raise ValueError(f"--{required_name} is required unless provided by --config")
    if args.group_size > 1 and not args.do_sample:
        raise ValueError("group_size > 1 requires --do_sample")
    if args.reward_objective_field not in {"objectives", "reward_objectives"}:
        parser.error(f"Unsupported objective field: {args.reward_objective_field}")
    args.tokenizer_dir = args.tokenizer_dir or args.model_path
    tok = load_tokenizer(args.tokenizer_dir)
    set_generation_padding_left(tok)
    if tok.pad_token_id is None:
        raise ValueError("tokenizer must have pad_token_id")
    prop_scales = json.loads(Path(args.prop_scales_json).read_text()) if args.prop_scales_json and Path(args.prop_scales_json).exists() else {}
    ds = ChemEditGRPODataset(
        args.train_file,
        tok,
        max_prompt_len=args.max_prompt_len,
        prompt_template=args.prompt_template,
        add_bos=args.add_bos,
        system_prompt=args.system_prompt,
    )
    explicit_arg_names = explicit_arg_names_from_argv(sys.argv[1:]) | set(config_defaults)
    reward_cfg = reward_config_from_args(args, explicit_arg_names=explicit_arg_names)
    if args.dry_run:
        summary = {
            "dry_run": True,
            "model_path": args.model_path,
            "adapter_path": args.adapter_path,
            "train_file": args.train_file,
            "dataset_stats": ds.stats,
            "reward": args.reward,
            "reward_objective_field": args.reward_objective_field,
            "reward_no_mode": bool(args.reward_no_mode),
            "reward_config": reward_cfg.__dict__,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "grad_accum": args.grad_accum,
            "max_steps": args.max_steps,
            "resume_from_checkpoint": args.resume_from_checkpoint,
            "resume_tag": args.resume_tag,
            "resume_global_step": args.resume_global_step,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    import deepspeed
    deepspeed.init_distributed()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank >= 0 else 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=42) if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None, collate_fn=GRPOPromptCollator(tok.pad_token_id))

    model = build_model(args, tok)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    with open(args.deepspeed_path, "r", encoding="utf-8") as f:
        ds_config = json.load(f)
    ds_config["gradient_accumulation_steps"] = args.grad_accum
    ds_config["train_micro_batch_size_per_gpu"] = args.batch_size * args.group_size
    engine, optimizer, _, _ = deepspeed.initialize(args=args, model=model, model_parameters=[p for p in model.parameters() if p.requires_grad], optimizer=optimizer, config=ds_config)
    resume_global_step = 0
    if args.resume_from_checkpoint:
        resume_tag = args.resume_tag
        load_path, client_state = engine.load_checkpoint(args.resume_from_checkpoint, tag=resume_tag)
        if load_path is None:
            raise RuntimeError(f"Failed to resume DeepSpeed checkpoint: dir={args.resume_from_checkpoint} tag={resume_tag}")
        resume_global_step = args.resume_global_step if args.resume_global_step >= 0 else infer_global_step_from_tag(resume_tag)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "event": "resumed_checkpoint",
                        "resume_from_checkpoint": args.resume_from_checkpoint,
                        "resume_tag": resume_tag,
                        "load_path": load_path,
                        "resume_global_step": resume_global_step,
                        "client_state_keys": sorted((client_state or {}).keys()),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)
        save_training_config(args.output_dir, args, {"dataset_stats": ds.stats})
        write_json(
            Path(args.output_dir) / "reward_config.json",
            {
                "prop_scales": prop_scales,
                "bad_reward_threshold": args.bad_reward_threshold,
                "reward": args.reward,
                "reward_objective_field": args.reward_objective_field,
                "reward_config": reward_cfg.__dict__,
            },
        )

    global_step = resume_global_step
    running = Counter()
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        iterator = tqdm(loader, desc=f"GRPO epoch {epoch + 1}", disable=rank != 0)
        for batch in iterator:
            prompt_ids = batch["prompt_input_ids"].to(device)
            prompt_attn = batch["prompt_attention_mask"].to(device)
            B = prompt_ids.size(0)
            input_len = prompt_ids.size(1)
            gen_prompt_ids = prompt_ids.repeat_interleave(args.group_size, dim=0)
            gen_prompt_attn = prompt_attn.repeat_interleave(args.group_size, dim=0)
            engine.module.eval()
            with torch.no_grad():
                gen_ids = engine.module.generate(
                    input_ids=gen_prompt_ids,
                    attention_mask=gen_prompt_attn,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            decoded = tok.batch_decode(gen_ids[:, input_len:].detach().cpu().tolist(), skip_special_tokens=False)
            parsed_outputs = [parse_generated_smiles(text) for text in decoded]
            rewards, infos = [], []
            for i, text in enumerate(decoded):
                prompt_idx = i // args.group_size
                meta = batch["meta"][prompt_idx]
                cand, parse_info = parsed_outputs[i]
                source = meta["source"] or {}
                scaffold_meta = dict(meta.get("scaffold_meta") or {})
                if meta.get("scaffold_type") and not scaffold_meta.get("scaffold_type"):
                    scaffold_meta["scaffold_type"] = meta.get("scaffold_type")
                scaffold = scaffold_to_smiles(meta.get("scaffold"), scaffold_meta)
                reward_constraint_mode = "no_scaffold" if args.reward_no_mode else meta.get("constraint_mode")
                selected_objectives = reward_objectives_from_meta(meta, args.reward_objective_field)
                reward_kwargs = dict(
                    cand_smiles=cand,
                    parse_info=parse_info,
                    source_smiles=source.get("canonical_smiles") or source.get("smiles", ""),
                    source_props=source.get("props", {}),
                    scaffold=scaffold,
                    constraint_mode=reward_constraint_mode,
                    scaffold_meta=scaffold_meta,
                    objectives=selected_objectives,
                    prop_scales=prop_scales,
                )
                reward, info = compute_edit_reward(
                    generated_text=text, config=reward_cfg, **reward_kwargs
                )
                rewards.append(reward)
                infos.append(info)
            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            bad_frac = float((rewards_t <= args.bad_reward_threshold).float().mean().detach().cpu())
            if all_reduce_bool((bad_frac > args.bad_frac_skip_threshold and not args.enable_recovery), device):
                continue
            labels = gen_ids.clone()
            labels[:, :input_len] = -100
            attn = gen_ids.ne(tok.pad_token_id).long()
            engine.module.train()
            pi_logp = sequence_logp(engine, gen_ids, attn, labels, args.grpo_logprob_reduction)
            with torch.no_grad():
                module = engine.module
                if hasattr(module, "disable_adapter"):
                    with module.disable_adapter():
                        ref_logp = sequence_logp(engine, gen_ids, attn, labels, args.grpo_logprob_reduction)
                else:
                    ref_logp = pi_logp.detach()
                old_logp = pi_logp.detach()
                grouped = rewards_t.view(B, args.group_size)
                adv = grouped - grouped.mean(dim=1, keepdim=True)
                if args.group_size > 1:
                    adv = adv / grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
                adv = adv.reshape(-1)
            ratio = torch.exp(pi_logp - old_logp)
            clipped = torch.clamp(ratio, 1 - args.clip_range, 1 + args.clip_range)
            pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            kl = (pi_logp - ref_logp)
            loss = pg_loss + args.kl_beta * (kl * kl).mean()
            engine.backward(loss)
            engine.step()
            global_step += 1

            for info in infos:
                for k in [
                    "format_invalid",
                    "rdkit_invalid",
                    "multi_component",
                    "scaffold_mismatch",
                    "copy_source",
                    "all_objectives_success",
                    "complete_edit_success",
                    "any_wrong_direction",
                    "property_hack",
                    "namespaced_token_leak",
                    "repetition_loop",
                    "hit_loose",
                    "hit_strict",
                    "single_hit_loose",
                    "single_hit_strict",
                    "multi_hit_loose",
                    "multi_hit_strict",
                    "strict_insufficient",
                    "multi_objective_partial_fail",
                    "logp_decrease_pass_tpsa_decrease_fail",
                    "tpsa_decrease_pass_logp_decrease_fail",
                    "logp_decrease_pass_tpsa_decrease_wrong_direction",
                    "logp_decrease_pass_tpsa_decrease_insufficient",
                    "tpsa_decrease_pass_logp_decrease_wrong_direction",
                    "tpsa_decrease_pass_logp_decrease_insufficient",
                    "logp_increase_pass_hba_increase_fail",
                    "logp_increase_pass_hbd_increase_fail",
                    "logp_increase_large_edit_soft",
                    "logp_increase_large_edit_hard",
                    "logp_hba_hbd_large_edit_extra",
                    "qed_decrease_large_edit_soft",
                    "qed_decrease_large_edit_hard",
                    "reward_hit_strict",
                    "reward_all_objectives_success",
                    "headroom_has_infeasible_objective",
                    "headroom_has_tight_objective",
                    "headroom_has_adjusted_threshold",
                ]:
                    running[k] += int(bool(info.get(k)))
                running["n"] += 1
            if rank == 0 and global_step % args.logging_steps == 0:
                n = max(1, running["n"])
                metrics = {
                    "step": global_step,
                    "loss": float(loss.detach().cpu()),
                    "mean_reward": float(rewards_t.mean().detach().cpu()),
                    "reward_std": float(rewards_t.std(unbiased=False).detach().cpu()),
                    "bad_frac": bad_frac,
                    "kl": float(kl.mean().detach().cpu()),
                    "avg_generated_len": float((attn.sum(dim=1) - input_len).float().mean().detach().cpu()),
                    "format_invalid_rate": running["format_invalid"] / n,
                    "rdkit_invalid_rate": running["rdkit_invalid"] / n,
                    "multi_component_rate": running["multi_component"] / n,
                    "scaffold_mismatch_rate": running["scaffold_mismatch"] / n,
                    "copy_source_rate": running["copy_source"] / n,
                    "property_success_rate": running["all_objectives_success"] / n,
                    "all_objectives_success_rate": running["all_objectives_success"] / n,
                    "complete_edit_success_rate": running["complete_edit_success"] / n,
                    "wrong_direction_rate": running["any_wrong_direction"] / n,
                    "property_hack_rate": running["property_hack"] / n,
                    "namespaced_token_leak_rate": running["namespaced_token_leak"] / n,
                    "repetition_loop_rate": running["repetition_loop"] / n,
                    "hit_loose_rate": running["hit_loose"] / n,
                    "hit_strict_rate": running["hit_strict"] / n,
                    "single_hit_loose_rate": running["single_hit_loose"] / n,
                    "single_hit_strict_rate": running["single_hit_strict"] / n,
                    "multi_hit_loose_rate": running["multi_hit_loose"] / n,
                    "multi_hit_strict_rate": running["multi_hit_strict"] / n,
                    "strict_insufficient_rate": running["strict_insufficient"] / n,
                    "multi_objective_partial_fail_rate": running["multi_objective_partial_fail"] / n,
                    "logp_decrease_pass_tpsa_decrease_fail_rate": running["logp_decrease_pass_tpsa_decrease_fail"] / n,
                    "tpsa_decrease_pass_logp_decrease_fail_rate": running["tpsa_decrease_pass_logp_decrease_fail"] / n,
                    "logp_decrease_pass_tpsa_decrease_wrong_direction_rate": running["logp_decrease_pass_tpsa_decrease_wrong_direction"] / n,
                    "logp_decrease_pass_tpsa_decrease_insufficient_rate": running["logp_decrease_pass_tpsa_decrease_insufficient"] / n,
                    "tpsa_decrease_pass_logp_decrease_wrong_direction_rate": running["tpsa_decrease_pass_logp_decrease_wrong_direction"] / n,
                    "tpsa_decrease_pass_logp_decrease_insufficient_rate": running["tpsa_decrease_pass_logp_decrease_insufficient"] / n,
                    "logp_increase_pass_hba_increase_fail_rate": running["logp_increase_pass_hba_increase_fail"] / n,
                    "logp_increase_pass_hbd_increase_fail_rate": running["logp_increase_pass_hbd_increase_fail"] / n,
                    "logp_increase_large_edit_soft_rate": running["logp_increase_large_edit_soft"] / n,
                    "logp_increase_large_edit_hard_rate": running["logp_increase_large_edit_hard"] / n,
                    "logp_hba_hbd_large_edit_extra_rate": running["logp_hba_hbd_large_edit_extra"] / n,
                    "qed_decrease_large_edit_soft_rate": running["qed_decrease_large_edit_soft"] / n,
                    "qed_decrease_large_edit_hard_rate": running["qed_decrease_large_edit_hard"] / n,
                    "reward_hit_strict_rate": running["reward_hit_strict"] / n,
                    "reward_all_objectives_success_rate": running["reward_all_objectives_success"] / n,
                    "headroom_infeasible_objective_rate": running["headroom_has_infeasible_objective"] / n,
                    "headroom_tight_objective_rate": running["headroom_has_tight_objective"] / n,
                    "headroom_adjusted_threshold_rate": running["headroom_has_adjusted_threshold"] / n,
                }
                print(json.dumps(metrics, ensure_ascii=False), flush=True)
                running.clear()
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                # DeepSpeed checkpoint saving is a collective operation: all
                # ranks must enter it, otherwise multi-GPU runs can hang.
                engine.save_checkpoint(args.output_dir, tag=f"step_{global_step}")
            if rank == 0 and args.save_steps > 0 and global_step % args.save_steps == 0:
                engine.module.save_pretrained(Path(args.output_dir) / f"adapter_step_{global_step}")
                tok.save_pretrained(Path(args.output_dir) / "tokenizer")
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break
    engine.save_checkpoint(args.output_dir, tag="final")
    if rank == 0:
        engine.module.save_pretrained(Path(args.output_dir) / "final_adapter")
        tok.save_pretrained(Path(args.output_dir) / "final_tok")


if __name__ == "__main__":
    main()
