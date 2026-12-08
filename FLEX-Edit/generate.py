#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate and evaluate FLEX-Edit predictions."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from utils.chem_edit_eval_utils import summarize_slices
from utils.chem_edit_parser import clean_generated_text_for_report, parse_generated_smiles
from utils.chemistry import (
    canonical_smiles,
    compute_properties,
    molecule_similarity,
    objective_success,
    scaffold_matches_molecule,
)
from utils.chem_edit_external_metrics import enrich_prediction_record, group_prediction_records, scaffold_to_smiles, summarize_enriched_groups, write_metrics_bundle
from utils.reward import (
    add_reward_args,
    compute_edit_reward,
    explicit_arg_names_from_argv,
    reward_config_from_args,
)

if TYPE_CHECKING:
    from torch import Tensor


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def batch_iter(rows: list[Any], batch_size: int):
    for i in range(0, len(rows), batch_size):
        yield rows[i : i + batch_size]


def set_generation_padding_left(tok: Any) -> None:
    """Use left padding for decoder-only batched generation."""

    try:
        tok.padding_side = "left"
    except Exception:
        pass
    inner = getattr(tok, "tok", None)
    if inner is not None:
        try:
            inner.padding_side = "left"
        except Exception:
            pass


def generation_eos_ids(tok: Any) -> list[int] | int | None:
    ids = []
    for token_id in [getattr(tok, "smiles_end_id", None), getattr(tok, "eos_token_id", None)]:
        if token_id is None:
            continue
        token_id = int(token_id)
        if token_id not in ids:
            ids.append(token_id)
    if not ids:
        return None
    if len(ids) == 1:
        return ids[0]
    return ids


def safe_batch_decode_generated(tok: Any, token_ids: Tensor) -> tuple[list[str], list[int]]:
    """Decode generated ids after replacing impossible ids with padding.

    Rare CUDA/sampling failures can leave out-of-range ids in a generated
    tensor. The tokenizer fast backend raises OverflowError on those ids, which
    would discard an otherwise usable sweep shard. We keep the record and mark
    how many ids were replaced so downstream diagnostics can inspect it.
    """

    import torch

    ids = token_ids.detach().cpu()
    try:
        vocab_size = int(len(tok))
    except Exception:
        vocab_size = int(getattr(tok, "vocab_size", 0) or getattr(getattr(tok, "tok", None), "vocab_size", 0))
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    if pad_id is None:
        pad_id = 0
    if vocab_size <= 0:
        texts = tok.batch_decode(ids.tolist(), skip_special_tokens=False)
        return texts, [0 for _ in range(ids.shape[0])]
    invalid_mask = (ids < 0) | (ids >= vocab_size)
    invalid_counts = invalid_mask.sum(dim=1).to(torch.int64).tolist()
    if bool(invalid_mask.any()):
        ids = ids.masked_fill(invalid_mask, int(pad_id))
    texts = tok.batch_decode(ids.tolist(), skip_special_tokens=False)
    return texts, [int(x) for x in invalid_counts]


def parse_ks(value: str, max_k: int) -> list[int]:
    ks = sorted({int(x.strip()) for x in value.split(",") if x.strip()})
    if not ks:
        raise ValueError("--rerank_ks cannot be empty")
    bad = [k for k in ks if k < 1]
    if bad:
        raise ValueError(f"rerank ks must be >= 1, got {bad}")
    filtered = [k for k in ks if k <= max_k]
    return filtered or [max_k]


def load_prop_scales(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def set_eval_seed(seed: int | None) -> None:
    if seed is None:
        return
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_candidate_reward(pred: dict[str, Any], prop_scales: dict[str, Any], reward_cfg: Any) -> dict[str, Any]:
    source = pred.get("source") or {}
    source_smiles = source.get("canonical_smiles") or source.get("smiles") or ""
    scaffold_meta = dict(pred.get("scaffold_meta") or {})
    if pred.get("scaffold_type") and not scaffold_meta.get("scaffold_type"):
        scaffold_meta["scaffold_type"] = pred.get("scaffold_type")
    reward, info = compute_edit_reward(
        cand_smiles=pred.get("candidate_smiles"),
        parse_info=pred.get("parse_info") or {},
        source_smiles=source_smiles,
        source_props=source.get("props") or {},
        scaffold=scaffold_to_smiles(pred.get("scaffold"), scaffold_meta),
        objectives=pred.get("reward_objectives") or pred.get("objectives") or [],
        constraint_mode=pred.get("constraint_mode"),
        scaffold_meta=scaffold_meta,
        prop_scales=prop_scales,
        generated_text=(pred.get("parse_info") or {}).get("raw_text") or pred.get("raw_generated_text") or pred.get("generated_text"),
        config=reward_cfg,
    )
    out = dict(pred)
    out["reward"] = float(reward)
    out["reward_info"] = info
    return out


def prompt_has_strict_threshold(pred: dict[str, Any]) -> bool:
    for obj in pred.get("reward_objectives") or pred.get("objectives") or []:
        try:
            threshold = float(obj.get("threshold", obj.get("effective_threshold", 0.0)) or 0.0)
        except Exception:
            threshold = 0.0
        if threshold > 0.0:
            return True
    return False


def prompt_hit_success(pred: dict[str, Any]) -> bool:
    enriched = pred.get("external_metrics") or {}
    prompt_eval = enriched.get("prompt_eval") or {}
    if "all_success" in prompt_eval:
        return bool(prompt_eval.get("all_success"))
    if prompt_has_strict_threshold(pred):
        return bool(enriched.get("hit_strict"))
    return bool(enriched.get("hit_loose"))


def candidate_sort_key(pred: dict[str, Any]) -> tuple[Any, ...]:
    enriched = pred.get("external_metrics") or {}
    reward_info = pred.get("reward_info") or {}
    sim = enriched.get("source_similarity")
    if sim is None:
        sim = -1.0
    strict_prompt = prompt_has_strict_threshold(pred)
    return (
        int(prompt_hit_success(pred)),
        int(bool(reward_info.get("reward_all_objectives_success") or reward_info.get("reward_hit_strict"))),
        int(bool(enriched.get("hit_strict"))),
        int(bool(enriched.get("hit_loose"))),
        float(pred.get("reward", -999.0)),
        -int(bool(reward_info.get("logp_decrease_pass_tpsa_decrease_fail"))),
        -int(bool(reward_info.get("tpsa_decrease_unchanged"))),
        -int(bool(strict_prompt and reward_info.get("strict_insufficient"))),
        int(bool(enriched.get("complete_edit_success"))),
        int(bool(enriched.get("same_scaffold_attachment"))),
        int(bool(enriched.get("rdkit_valid"))),
        int(bool(enriched.get("single_component"))),
        -int(bool(enriched.get("property_hack"))),
        float(sim),
        -int(pred.get("sequence_index") or 0),
    )


def select_reranked_candidates(preds: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    groups = group_prediction_records([enrich_prediction_record(p) for p in preds])
    selected = []
    for group in groups:
        pool = [r for r in group if int(r.get("sequence_index") or 0) < k]
        if not pool:
            continue
        best = dict(max(pool, key=candidate_sort_key))
        best["rerank_method"] = "paper_selector"
        best["rerank_k"] = k
        best["rerank_selected_sequence_index"] = best.get("sequence_index")
        selected.append(best)
    return selected


def evaluate_candidate(item: dict[str, Any], generated_text: str, seq_idx: int, keep_raw_generated_text: bool = False) -> dict[str, Any]:
    cand, parse_info = parse_generated_smiles(generated_text)
    report_text = clean_generated_text_for_report(generated_text)
    source = item.get("source") or {}
    source_smiles = source.get("canonical_smiles") or source.get("smiles") or ""
    source_props = source.get("props") or {}
    scaffold = scaffold_to_smiles(item.get("scaffold"), item.get("scaffold_meta") or {})
    objectives = item.get("reward_objectives") or item.get("objectives") or []
    cand_canon = canonical_smiles(cand) if cand else None
    props = compute_properties(cand_canon) if cand_canon else None
    rdkit_valid = props is not None
    single = bool(cand_canon and "." not in cand_canon)
    scaffold_match = bool(cand_canon and scaffold_matches_molecule(scaffold, cand_canon))
    obj_eval = objective_success(source_props, props or {}, objectives) if props else {"all_objectives_success": False, "success_flags": {}, "wrong_direction_flags": {}, "any_wrong_direction": False}
    source_canon = canonical_smiles(source_smiles)
    copy_source = bool(source_canon and cand_canon and source_canon == cand_canon)
    sim = molecule_similarity(source_canon, cand_canon) if source_canon and cand_canon else None
    heavy_delta = None
    if props and source_props and "heavy_atoms" in props:
        src_heavy = source_props.get("heavy_atoms")
        if src_heavy is None:
            src_heavy = source_props.get("heavy_atom_count")
        if src_heavy is not None:
            heavy_delta = props["heavy_atoms"] - float(src_heavy)
    direction_success = bool(obj_eval.get("success_flags")) and not bool(obj_eval.get("any_wrong_direction"))
    result = {
        "case_row_id": item.get("case_row_id"),
        "prompt_id": item.get("prompt_id"),
        "external_eval_id": item.get("external_eval_id"),
        "task_id": item.get("task_id"),
        "task_group": item.get("task_group"),
        "molstm_source_index": item.get("molstm_source_index"),
        "constraint_mode": item.get("constraint_mode"),
        "scaffold_type": item.get("scaffold_type") or (item.get("scaffold_meta") or {}).get("scaffold_type"),
        "sequence_index": seq_idx,
        "prompt": item.get("prompt"),
        "generated_text": report_text,
        "candidate_smiles": cand,
        "candidate_canonical": cand_canon,
        "candidate_props": props,
        "format_valid": bool(parse_info.get("format_valid")),
        "rdkit_valid": rdkit_valid,
        "single_component": single,
        "multi_component": bool(cand_canon and "." in cand_canon),
        "scaffold_match": scaffold_match,
        "copy_source": copy_source,
        "wrong_direction": bool(obj_eval.get("any_wrong_direction")),
        "property_direction_success": direction_success,
        "property_threshold_success": bool(obj_eval.get("all_objectives_success")),
        "all_objectives_success": bool(obj_eval.get("all_objectives_success")),
        "objective_eval": obj_eval,
        "source_similarity": sim,
        "heavy_atom_delta": heavy_delta,
        "formal_charge": props.get("formal_charge") if props else None,
        "source": source,
        "scaffold": scaffold,
        "scaffold_meta": item.get("scaffold_meta", {}),
        "objectives": objectives,
        "objective_signature": item.get("objective_signature"),
        "num_objectives": item.get("num_objectives"),
        "difficulty": item.get("difficulty"),
        "benchmark_flags": item.get("benchmark_flags", {}),
    }
    if keep_raw_generated_text and report_text != generated_text:
        result["raw_generated_text"] = generated_text
    result["parse_info"] = parse_info
    return result


def markdown(metrics: dict[str, Any]) -> str:
    overall = metrics.get("overall", {})
    lines = ["# FLEX-Edit metrics", ""]
    for k, v in overall.items():
        if isinstance(v, (int, float, str)) or v is None:
            lines.append(f"- `{k}`: {v}")
    return "\n".join(lines) + "\n"


def compact_mode_metrics_for_console(external_metrics: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for mode, values in (external_metrics.get("mode_specific_metrics") or {}).items():
        if mode == "hard_scaffold":
            keys = [
                "count_prompts",
                "valid_ratio",
                "hit_ratio_strict",
                "attachment_scaffold_match_rate",
                "hard_complete_success_rate",
                "copy_source_rate",
                "wrong_direction_rate",
                "property_hack_rate",
            ]
        elif mode == "flexible_scaffold":
            keys = [
                "count_prompts",
                "valid_ratio",
                "hit_ratio_strict",
                "flex_property_success_rate",
                "flex_scaffold_retained_murcko_ratio",
                "flex_scaffold_changed_murcko_ratio",
                "flex_retained_success_rate",
                "flex_relaxed_success_rate",
                "failed_relaxation_rate",
                "copy_source_rate",
                "wrong_direction_rate",
                "property_hack_rate",
            ]
        else:
            keys = [
                "count_prompts",
                "valid_ratio",
                "hit_ratio_strict",
                "no_scaffold_property_success_rate",
                "copy_source_rate",
                "wrong_direction_rate",
                "property_hack_rate",
                "large_edit_rate",
            ]
        compact[mode] = {key: values.get(key) for key in keys}
    return compact


def external_metric(row: dict[str, Any], key: str) -> Any:
    return (row.get("external_metrics") or {}).get(key)


def sync_external_metrics(pred: dict[str, Any], enriched: dict[str, Any]) -> dict[str, Any]:
    """Copy frequently inspected external metrics to top-level prediction fields."""

    out = dict(pred)
    metrics = enriched.get("external_metrics") or {}
    if out.get("source_similarity") is None and metrics.get("source_similarity") is not None:
        out["source_similarity"] = metrics.get("source_similarity")
    if out.get("heavy_atom_delta") is None and metrics.get("heavy_atom_delta") is not None:
        out["heavy_atom_delta"] = metrics.get("heavy_atom_delta")
    low_similarity = metrics.get("low_similarity_lt_0.25")
    if low_similarity is not None:
        out["low_similarity"] = bool(low_similarity)
        out["low_similarity_lt_0.25"] = bool(low_similarity)
    if metrics.get("large_heavy_delta") is not None:
        out["large_heavy_delta"] = bool(metrics.get("large_heavy_delta"))
    if metrics.get("property_hack") is not None:
        out["property_hack"] = bool(metrics.get("property_hack"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and evaluate molecular edits.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--tokenizer_dir", default=None)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--output_dir", default="runs/evaluation")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--do_sample", action="store_true", default=False)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling generation; greedy decoding is deterministic.")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--prompt_template", choices=["legacy", "plain", "qwen_chat"], default="qwen_chat")
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--add_bos", action="store_true", default=False)
    parser.add_argument("--keep_raw_generated_text", action="store_true", default=False)
    parser.add_argument("--rerank", action="store_true", default=False)
    parser.add_argument("--rerank_ks", default="4,8,16")
    parser.add_argument("--prop_scales_json", default=str(Path(__file__).with_name("config") / "property_scales.json"))
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    add_reward_args(parser)
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM

    from utils.train_io import bos_token, build_prompt_for_template, ensure_output_dir, load_tokenizer, write_json, write_jsonl

    script_started_at = time.time()
    set_eval_seed(args.seed)

    out_dir = ensure_output_dir(args.output_dir, overwrite=args.overwrite)
    args.tokenizer_dir = args.tokenizer_dir or args.model_path
    tok = load_tokenizer(args.tokenizer_dir)
    set_generation_padding_left(tok)
    rows = read_jsonl(Path(args.eval_file))
    if args.limit:
        rows = rows[: args.limit]
    if args.dry_run:
        summary = {
            "dry_run": True,
            "eval_file": args.eval_file,
            "rows": len(rows),
            "model_path": args.model_path,
            "adapter_path": args.adapter_path,
            "num_return_sequences": args.num_return_sequences,
            "rerank": args.rerank,
            "seed": args.seed,
        }
        write_json(out_dir / "dry_run_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    write_json(out_dir / "eval_config.json", vars(args))
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if args.dtype != "auto":
        dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True,
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    bos = bos_token(tok, add_bos=args.add_bos)
    eos_ids = generation_eos_ids(tok)
    preds = []
    generation_started_at = time.time()
    sampling_kwargs = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k} if args.do_sample else {}
    for batch in tqdm(list(batch_iter(rows, args.batch_size)), desc="eval"):
        prompts = [
            bos
            + build_prompt_for_template(
                x["prompt"],
                prompt_template=args.prompt_template,
                system_prompt=args.system_prompt,
                add_assistant_prefix=True,
            )
            for x in batch
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False).to(device)
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.num_return_sequences,
                do_sample=args.do_sample,
                remove_invalid_values=True,
                renormalize_logits=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids,
                **sampling_kwargs,
            )
        texts, invalid_token_counts = safe_batch_decode_generated(tok, gen[:, input_len:])
        expanded = []
        for item in batch:
            expanded.extend([item] * args.num_return_sequences)
        for i, (item, text) in enumerate(zip(expanded, texts)):
            pred = evaluate_candidate(item, text, i % args.num_return_sequences, keep_raw_generated_text=args.keep_raw_generated_text)
            invalid_count = invalid_token_counts[i] if i < len(invalid_token_counts) else 0
            if invalid_count:
                pred["decode_invalid_token_count"] = invalid_count
                pred["decode_invalid_token_replaced"] = True
            preds.append(pred)

    prop_scales = load_prop_scales(args.prop_scales_json)
    if args.rerank:
        from utils.reward import RewardConfig

        selector_path = Path(__file__).with_name("config") / "paper_selector.json"
        selector_config = json.loads(selector_path.read_text(encoding="utf-8"))["reward"]
        explicit = explicit_arg_names_from_argv(sys.argv[1:])
        if explicit.intersection(selector_config):
            reward_cfg = reward_config_from_args(args, explicit_arg_names=explicit)
            for key, value in selector_config.items():
                if key not in explicit:
                    setattr(reward_cfg, key, value)
        else:
            reward_cfg = RewardConfig(**selector_config)
        preds = [add_candidate_reward(p, prop_scales, reward_cfg) for p in preds]
    enriched_preds = [enrich_prediction_record(p) for p in preds]
    preds = [sync_external_metrics(pred, enriched) for pred, enriched in zip(preds, enriched_preds)]
    enriched_preds = [enrich_prediction_record(p) for p in preds]
    external_groups = group_prediction_records(enriched_preds)
    external_metrics = summarize_enriched_groups(external_groups)
    write_metrics_bundle(out_dir / "external_metrics", external_metrics, external_groups, title="FLEX-Edit external metrics")
    write_json(out_dir / "mode_specific_metrics.json", external_metrics.get("mode_specific_metrics", {}))

    metrics = summarize_slices(preds)
    write_jsonl(out_dir / "predictions.jsonl", preds)
    if args.num_return_sequences > 1:
        write_jsonl(out_dir / "sampled_candidates.jsonl", preds)
    write_json(out_dir / "metrics.json", metrics)
    (out_dir / "metrics.md").write_text(markdown(metrics), encoding="utf-8")
    if args.rerank and args.num_return_sequences > 1:
        rerank_summary = {}
        for k in parse_ks(args.rerank_ks, args.num_return_sequences):
            selected = select_reranked_candidates(preds, k)
            write_jsonl(out_dir / f"rerank_k{k}_predictions.jsonl", selected)
            selected_groups = group_prediction_records([enrich_prediction_record(p) for p in selected])
            selected_external = summarize_enriched_groups(selected_groups)
            rerank_summary[f"rerank@{k}"] = selected_external
            write_metrics_bundle(
                out_dir / f"rerank_k{k}_metrics",
                selected_external,
                selected_groups,
                title=f"rerank@{k}",
            )
        write_json(out_dir / "rerank_summary.json", rerank_summary)
    write_jsonl(out_dir / "bad_examples_invalid.jsonl", [r for r in preds if not r["rdkit_valid"]][:500])
    write_jsonl(out_dir / "bad_examples_scaffold_mismatch.jsonl", [r for r in preds if r["rdkit_valid"] and not r["scaffold_match"]][:500])
    write_jsonl(out_dir / "bad_examples_copy_source.jsonl", [r for r in preds if r["copy_source"]][:500])
    write_jsonl(out_dir / "bad_examples_wrong_direction.jsonl", [r for r in preds if r["wrong_direction"]][:500])
    write_jsonl(out_dir / "bad_examples_property_hack.jsonl", [r for r in enriched_preds if (r.get("external_metrics") or {}).get("property_hack")][:500])
    write_jsonl(out_dir / "bad_examples_namespaced_token_leak.jsonl", [r for r in enriched_preds if (r.get("external_metrics") or {}).get("namespaced_token_leak")][:500])
    write_jsonl(out_dir / "bad_examples_repetition_loop.jsonl", [r for r in enriched_preds if (r.get("external_metrics") or {}).get("repetition_loop")][:500])
    write_jsonl(
        out_dir / "bad_examples_hard_scaffold_mismatch.jsonl",
        [
            r
            for r in enriched_preds
            if external_metric(r, "constraint_mode") == "hard_scaffold"
            and external_metric(r, "rdkit_valid")
            and not external_metric(r, "same_scaffold_attachment")
        ][:500],
    )
    write_jsonl(
        out_dir / "bad_examples_flexible_failed_relaxation.jsonl",
        [
            r
            for r in enriched_preds
            if external_metric(r, "constraint_mode") == "flexible_scaffold" and external_metric(r, "failed_relaxation")
        ][:500],
    )
    write_jsonl(
        out_dir / "bad_examples_no_scaffold_property_hack.jsonl",
        [
            r
            for r in enriched_preds
            if external_metric(r, "constraint_mode") == "no_scaffold" and external_metric(r, "property_hack")
        ][:500],
    )
    generation_elapsed_sec = time.time() - generation_started_at
    total_elapsed_sec = time.time() - script_started_at
    eval_config = vars(args).copy()
    eval_config.update(
        {
            "rows": len(rows),
            "candidate_count": len(preds),
            "generation_elapsed_sec": generation_elapsed_sec,
            "total_elapsed_sec": total_elapsed_sec,
            "generation_sec_per_prompt": generation_elapsed_sec / max(1, len(rows)),
            "generation_sec_per_candidate": generation_elapsed_sec / max(1, len(preds)),
            "total_sec_per_prompt": total_elapsed_sec / max(1, len(rows)),
            "total_sec_per_candidate": total_elapsed_sec / max(1, len(preds)),
        }
    )
    write_json(out_dir / "eval_config.json", eval_config)
    print(
        json.dumps(
            {
                "legacy_overall": metrics["overall"],
                "mode_specific_metrics": compact_mode_metrics_for_console(external_metrics),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
