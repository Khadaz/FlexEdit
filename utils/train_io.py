# -*- coding: utf-8 -*-
"""Small shared IO/tokenizer helpers for training scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from transformers import AutoTokenizer

try:
    from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer
except Exception:  # pragma: no cover
    SmilesAwareTokenizer = None


# Qwen has bos_token=None. Do not fall back to LLaMA-style "<s>" for no-BOS
# tokenizers; callers can still opt into BOS when the tokenizer defines one.
DEFAULT_START = ""
DEFAULT_END = "</s>"

SYS_PROMPT_ = (
    "You are a large language model specialized in chemical molecules. "
    "You can represent and understand molecules through SMILES sequences, "
    "and you can also interpret molecular semantic information from natural "
    "language descriptions and link it to the corresponding molecules. "
    "Your primary task is to strictly follow the Instruction template provided "
    "by the user and generate the required outputs accordingly."
)


def build_prompt(instruction: str) -> str:
    return f"{SYS_PROMPT_}\n### Instruction:\n{instruction}\n### Answer:\n"


def build_prompt_for_template(
    instruction: str,
    prompt_template: str = "legacy",
    system_prompt: str | None = None,
    add_assistant_prefix: bool = True,
) -> str:
    """Build a prompt with a named template.

    - ``legacy`` uses the original instruction/answer wrapper.
    - ``plain`` returns the input text unchanged.
    - ``qwen_chat`` uses Qwen chat tokens and intentionally adds no BOS.
    """

    if prompt_template == "legacy":
        return build_prompt(instruction)
    if prompt_template == "plain":
        return instruction
    if prompt_template == "qwen_chat":
        from utils.qwen_prompt_template import build_qwen_chat_prompt

        return build_qwen_chat_prompt(
            user_content=instruction,
            system_prompt=system_prompt,
            add_assistant_prefix=add_assistant_prefix,
        )
    raise ValueError(f"unknown prompt_template={prompt_template!r}; use legacy, plain, or qwen_chat")


def load_tokenizer(tokenizer_dir: str):
    if SmilesAwareTokenizer is not None:
        tok = SmilesAwareTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    else:
        tok = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    if getattr(tok, "pad_token_id", None) is None:
        if hasattr(tok, "tok"):
            tok.tok.add_special_tokens({"pad_token": "<PAD>"})
            tok.pad_token_id = tok.tok.pad_token_id
        else:
            tok.add_special_tokens({"pad_token": "<PAD>"})
    try:
        tok.padding_side = "right"
        if hasattr(tok, "tok"):
            tok.tok.padding_side = "right"
    except Exception:
        pass
    return tok


def set_tokenizer_padding_side(tokenizer: Any, padding_side: str) -> None:
    """Set padding side on wrapper tokenizers and their inner HF tokenizer."""

    if padding_side not in {"left", "right"}:
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}")
    try:
        tokenizer.padding_side = padding_side
    except Exception:
        pass
    inner = getattr(tokenizer, "tok", None)
    if inner is not None:
        try:
            inner.padding_side = padding_side
        except Exception:
            pass


def set_generation_padding_left(tokenizer: Any) -> None:
    """Use left padding for decoder-only batched generation."""

    set_tokenizer_padding_side(tokenizer, "left")


def token_string(tokenizer: Any, token_id: int | None, fallback: str) -> str:
    if token_id is None:
        return fallback
    try:
        tok = tokenizer.convert_ids_to_tokens(token_id)
        if isinstance(tok, str) and tok:
            return tok
    except Exception:
        pass
    return fallback


def bos_token(tokenizer: Any, add_bos: bool = True) -> str:
    if not add_bos:
        return ""
    return token_string(tokenizer, getattr(tokenizer, "bos_token_id", None), DEFAULT_START)


def eos_token(tokenizer: Any) -> str:
    return token_string(tokenizer, getattr(tokenizer, "eos_token_id", None), DEFAULT_END)


def read_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"bad JSON in {path}:{line_no}: {exc}") from exc
            yield item


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_output_dir(path: str | Path, overwrite: bool = False) -> Path:
    out = Path(path)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} exists and is not empty; pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_training_config(output_dir: str | Path, args: Any, extra: dict[str, Any] | None = None) -> None:
    payload = dict(vars(args)) if hasattr(args, "__dict__") else {}
    if extra:
        payload.update(extra)
    write_json(Path(output_dir) / "training_config.json", payload)


def resolve_jsonl_files(file_arg: str | None, dir_arg: str | None) -> list[str]:
    if file_arg:
        return [file_arg]
    if dir_arg:
        files = sorted(str(p) for p in Path(dir_arg).glob("*.jsonl"))
        if files:
            return files
    raise ValueError("Provide --train_file/--valid_file or a directory fallback containing .jsonl files")


def parse_target_modules(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def resize_model_embeddings_if_needed(model: Any, tokenizer: Any) -> bool:
    tok_vocab = len(tokenizer)
    model_vocab = model.get_input_embeddings().weight.size(0)
    if tok_vocab != model_vocab:
        model.resize_token_embeddings(tok_vocab)
        if hasattr(model, "config"):
            model.config.vocab_size = tok_vocab
        return True
    return False
