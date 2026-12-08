#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export a split-embedding warmup checkpoint to a standard HuggingFace checkpoint.

Molecular warmup can freeze the original tokenizer rows while training only the new
molecular-token rows. That training-time model saves split tensors:

  model.embed_tokens.old_emb.weight
  model.embed_tokens.new_emb.weight
  lm_head.old_head.weight
  lm_head.new_head.weight

Downstream training scripts load models through
AutoModelForCausalLM, which expects:

  model.embed_tokens.weight
  lm_head.weight

The exporter supports a single safetensors file or an indexed set of shards.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


SPLIT_TO_MERGED = {
    "model.embed_tokens.weight": (
        "model.embed_tokens.old_emb.weight",
        "model.embed_tokens.new_emb.weight",
    ),
    "lm_head.weight": (
        "lm_head.old_head.weight",
        "lm_head.new_head.weight",
    ),
}
WEIGHTS = "model.safetensors"
WEIGHTS_INDEX = "model.safetensors.index.json"
MODEL_CONFIGS = {
    "config.json", "generation_config.json", "tokenizer_config.json", "smiles_aware_config.json",
}
MODEL_FILES = MODEL_CONFIGS | {
    "tokenizer.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "tokenizer.model", "spiece.model",
    "chat_template.jinja", "smiles_added_tokens_bpe.json",
    "LICENSE", "LICENSE.txt", "LICENSE.Qwen", "NOTICE", "NOTICE.txt",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


@contextmanager
def export_directory(path: Path, overwrite: bool, dry_run: bool) -> Iterator[Path]:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Output must be a directory: {path}")
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"{path} exists and is not empty; pass --overwrite")
    if dry_run:
        yield path
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.mkdir()
    previous = partial / "previous"
    published = False
    try:
        checkpoint = partial / "checkpoint"
        checkpoint.mkdir()
        yield checkpoint
        if overwrite and path.exists():
            path.rename(previous)
        checkpoint.rename(path)
        published = True
    except BaseException:
        if previous.exists():
            previous.rename(path)
        raise
    finally:
        if published or not previous.exists():
            shutil.rmtree(partial)


def copy_sidecar_files(src_dir: Path, out_dir: Path, dry_run: bool) -> list[str]:
    names = set(MODEL_FILES)
    config_path = src_dir / "smiles_aware_config.json"
    smiles_config = read_json(config_path) if config_path.is_file() else None
    if smiles_config is not None and "smiles_tokens_json" in smiles_config:
        chunk_reference = smiles_config.pop("smiles_tokens_json")
        if chunk_reference is not None:
            chunk_name = PureWindowsPath(chunk_reference).name
            chunk_path = src_dir / chunk_name
            if not chunk_name.endswith(".json") or not chunk_path.is_file():
                raise FileNotFoundError(f"Expected the SMILES token vocabulary beside {config_path}: {chunk_name}")
            records = json.loads(chunk_path.read_text(encoding="utf-8"))
            if not isinstance(records, list) or not all(
                isinstance(record, dict) and isinstance(record.get("content"), str) for record in records
            ):
                raise ValueError(f"Invalid SMILES token vocabulary: {chunk_name}")
            names.add(chunk_name)
            smiles_config["smiles_tokens_json"] = chunk_name

    copied: list[str] = []
    for name in sorted(names):
        source = src_dir / name
        if not source.is_file():
            continue
        copied.append(name)
        if dry_run:
            continue
        if name in MODEL_CONFIGS:
            config = smiles_config if name == config_path.name else read_json(source)
            for field in ("_name_or_path", "name_or_path"):
                config.pop(field, None)
            if name == "tokenizer_config.json":
                # Hugging Face resolves tokenizer.json from the model directory.
                config.pop("tokenizer_file", None)
            write_json(out_dir / name, config)
        else:
            shutil.copy2(source, out_dir / name)
    return copied


def validate_split_keys(weight_map: dict[str, str], allow_already_merged: bool) -> str:
    split_keys = {k for pair in SPLIT_TO_MERGED.values() for k in pair}
    merged_keys = set(SPLIT_TO_MERGED)
    has_split = split_keys.issubset(weight_map)
    has_merged = merged_keys.issubset(weight_map)

    if has_split and not merged_keys.intersection(weight_map):
        return "split"
    if has_merged and not split_keys.intersection(weight_map) and allow_already_merged:
        return "already_merged"

    missing = sorted(split_keys - set(weight_map))
    present_merged = sorted(merged_keys & set(weight_map))
    raise ValueError(
        "input checkpoint does not have the required split embedding tensors. "
        f"missing_split_keys={missing}; present_merged_keys={present_merged}"
    )


def load_shard(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(path, framework="pt", device="cpu") as f:
        return {key: f.get_tensor(key) for key in f.keys()}


def merge_pair(tensors: dict[str, torch.Tensor], merged_key: str, old_key: str, new_key: str) -> dict[str, Any]:
    old = tensors.pop(old_key)
    new = tensors.pop(new_key)
    if old.ndim != new.ndim:
        raise ValueError(f"rank mismatch for {merged_key}: old={tuple(old.shape)} new={tuple(new.shape)}")
    if old.shape[1:] != new.shape[1:]:
        raise ValueError(f"shape mismatch for {merged_key}: old={tuple(old.shape)} new={tuple(new.shape)}")
    if old.dtype != new.dtype:
        raise ValueError(f"dtype mismatch for {merged_key}: old={old.dtype} new={new.dtype}")
    merged = torch.cat([old, new], dim=0).contiguous()
    tensors[merged_key] = merged
    return {
        "merged_key": merged_key,
        "old_key": old_key,
        "new_key": new_key,
        "old_shape": list(old.shape),
        "new_shape": list(new.shape),
        "merged_shape": list(merged.shape),
        "dtype": str(merged.dtype),
        "nbytes": tensor_nbytes(merged),
    }


def export_checkpoint(src_dir: Path, out_dir: Path, *, overwrite: bool, dry_run: bool, allow_already_merged: bool) -> dict[str, Any]:
    source = src_dir.resolve()
    destination = out_dir.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Input and output checkpoint directories must be separate.")
    index_path = src_dir / WEIGHTS_INDEX
    sharded = index_path.is_file()
    if sharded:
        index = read_json(index_path)
        weight_map: dict[str, str] = index["weight_map"]
        total_size = index.get("metadata", {}).get("total_size")
    else:
        path = src_dir / WEIGHTS
        if not path.is_file():
            raise FileNotFoundError(f"Expected {WEIGHTS} or {WEIGHTS_INDEX} in {src_dir}")
        with safe_open(path, framework="pt", device="cpu") as f:
            weight_map = {key: WEIGHTS for key in f.keys()}
        total_size = None
    mode = validate_split_keys(weight_map, allow_already_merged=allow_already_merged)
    shard_to_keys: dict[str, set[str]] = defaultdict(set)
    for key, shard in weight_map.items():
        if PureWindowsPath(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid safetensors filename in checkpoint index: {shard}")
        shard_to_keys[shard].add(key)

    new_weight_map = dict(weight_map)
    merge_reports: list[dict[str, Any]] = []
    written_shards: list[str] = []
    if mode == "split":
        total_size = 0

    with export_directory(out_dir, overwrite, dry_run) as output:
        copied = copy_sidecar_files(src_dir, output, dry_run)
        for number, (shard, keys) in enumerate(sorted(shard_to_keys.items()), 1):
            path = src_dir / shard
            print(f"Processing {shard} ({number}/{len(shard_to_keys)})", file=sys.stderr, flush=True)
            with safe_open(path, framework="pt", device="cpu") as f:
                if set(f.keys()) != keys:
                    raise ValueError(f"Checkpoint index does not match the tensors in {shard}")
                metadata = f.metadata()

            if mode == "already_merged":
                if not dry_run:
                    if metadata == {"format": "pt"}:
                        shutil.copy2(path, output / shard)
                    else:
                        save_file(load_shard(path), output / shard, metadata={"format": "pt"})
                written_shards.append(shard)
                continue

            tensors = load_shard(path)
            for merged_key, (old_key, new_key) in SPLIT_TO_MERGED.items():
                if weight_map[old_key] == shard:
                    if weight_map[new_key] != shard:
                        with safe_open(src_dir / weight_map[new_key], framework="pt", device="cpu") as f:
                            tensors[new_key] = f.get_tensor(new_key)
                    merge_reports.append(merge_pair(tensors, merged_key, old_key, new_key))
                    new_weight_map.pop(old_key)
                    new_weight_map.pop(new_key)
                    new_weight_map[merged_key] = shard
                elif weight_map[new_key] == shard:
                    tensors.pop(new_key)
            if tensors:
                total_size += sum(tensor_nbytes(tensor) for tensor in tensors.values())
                if not dry_run:
                    save_file(tensors, output / shard, metadata={"format": "pt"})
                written_shards.append(shard)
            del tensors

        if sharded and not dry_run:
            metadata = {"total_size": total_size} if isinstance(total_size, int) else {}
            write_json(output / WEIGHTS_INDEX, {"metadata": metadata, "weight_map": new_weight_map})

    report = {
        "mode": mode,
        "input_dir": str(src_dir),
        "output_dir": str(out_dir),
        "dry_run": dry_run,
        "copied_files": copied,
        "written_shards": written_shards,
        "merge_reports": merge_reports,
        "num_tensors_before": len(weight_map),
        "num_tensors_after": len(new_weight_map),
        "total_size": total_size,
    }
    if mode == "already_merged":
        report["copied_shards"] = written_shards
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a split-embedding warmup checkpoint to standard HF safetensors.")
    parser.add_argument("--input_dir", required=True, help="Split-embedding warmup checkpoint directory, e.g. .../final_model")
    parser.add_argument("--output_dir", required=True, help="Output standard HuggingFace checkpoint dir")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--allow_already_merged", action="store_true")
    args = parser.parse_args()

    report = export_checkpoint(
        Path(args.input_dir),
        Path(args.output_dir),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        allow_already_merged=args.allow_already_merged,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
