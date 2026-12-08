#!/usr/bin/env python3
"""Export a standalone Hugging Face checkpoint from the supplied SFT base and GRPO adapter."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from utils.train_io import load_tokenizer


TOKENIZER_FILES = (
    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json',
    'vocab.json', 'merges.txt', 'chat_template.jinja', 'smiles_aware_config.json',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    tokenizer_path = args.tokenizer or args.base
    partial = args.output.with_name(args.output.name + '.partial')
    if args.output.exists() or partial.exists():
        parser.error(f'Choose a new output directory: {args.output}')
    torch.set_num_threads(args.threads)
    print(f'Loading SFT model {args.base.name} on CPU', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.float16, low_cpu_mem_usage=True, local_files_only=True, use_safetensors=True,
    )
    tokenizer = load_tokenizer(str(tokenizer_path))
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError('Embedding count and molecule tokenizer size differ')
    print(f'Merging {args.adapter.name}', flush=True)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False, local_files_only=True)
    model = model.merge_and_unload(safe_merge=True)
    model.config._name_or_path = ''
    print(f'Writing sharded safetensors to {partial}', flush=True)
    model.save_pretrained(partial, safe_serialization=True, max_shard_size='5GB')
    for name in TOKENIZER_FILES:
        shutil.copyfile(tokenizer_path / name, partial / name)
    os.rename(partial, args.output)
    print(f'Exported {args.output}', flush=True)


if __name__ == '__main__':
    main()
