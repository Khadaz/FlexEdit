# -*- coding: utf-8 -*-
"""Embedding helpers for extending the tokenizer with molecular tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim


class SplitEmbedding(nn.Module):
    """Embedding split at the *old tokenizer* boundary.

    ``old_emb`` is frozen. ``new_emb`` contains every token id at or above the
    old tokenizer length, including rows that may already exist only because an
    older checkpoint padded the embedding matrix.
    """

    def __init__(self, old_weight: torch.Tensor, new_init: torch.Tensor):
        super().__init__()
        num_old, dim = old_weight.shape
        num_new, dim2 = new_init.shape
        if dim != dim2:
            raise ValueError(f"embedding dim mismatch: old={dim}, new={dim2}")
        self.num_old = int(num_old)
        self.old_emb = nn.Embedding.from_pretrained(old_weight, freeze=True)
        self.new_emb = nn.Embedding(int(num_new), int(dim))
        with torch.no_grad():
            self.new_emb.weight.copy_(new_init)

    @property
    def embedding_dim(self) -> int:
        return int(self.old_emb.embedding_dim)

    @property
    def num_embeddings(self) -> int:
        return int(self.num_old + self.new_emb.num_embeddings)

    def forward(self, input_ids: torch.LongTensor) -> torch.Tensor:
        old_mask = input_ids < self.num_old
        new_mask = ~old_mask
        out = torch.zeros(
            *input_ids.shape,
            self.embedding_dim,
            device=input_ids.device,
            dtype=self.old_emb.weight.dtype,
        )
        if old_mask.any():
            out[old_mask] = self.old_emb(input_ids[old_mask])
        if new_mask.any():
            out[new_mask] = self.new_emb(input_ids[new_mask] - self.num_old)
        return out


class SplitLMHead(nn.Module):
    """LM head split at the old tokenizer boundary.

    Qwen has ``tie_word_embeddings=False``, so the output projection must keep
    the original lm_head rows rather than reusing input embedding weights.
    """

    def __init__(self, old_weight: torch.Tensor, new_init: torch.Tensor, bias: bool = False):
        super().__init__()
        num_old, dim = old_weight.shape
        num_new, dim2 = new_init.shape
        if dim != dim2:
            raise ValueError(f"lm_head dim mismatch: old={dim}, new={dim2}")
        self.num_old = int(num_old)
        self.old_head = nn.Embedding.from_pretrained(old_weight, freeze=True)
        self.new_head = nn.Embedding(int(num_new), int(dim))
        with torch.no_grad():
            self.new_head.weight.copy_(new_init)
        self.in_features = int(dim)
        self.out_features = int(num_old + num_new)
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        hidden = hidden_states.reshape(-1, shape[-1])
        logits_old = hidden @ self.old_head.weight.t()
        logits_new = hidden @ self.new_head.weight.t()
        logits = torch.cat([logits_old, logits_new], dim=-1)
        if self.bias is not None:
            logits = logits + self.bias
        return logits.view(*shape[:-1], -1)


@torch.no_grad()
def install_split_embeddings(
    model: torch.nn.Module,
    *,
    tokenizer_len: int,
    original_vocab_size: int,
) -> torch.nn.Module:
    """Install split embeddings using the old tokenizer vocab boundary.

    This differs from the legacy helper in one important way: the split point is
    ``original_vocab_size``, not the current model embedding row count. Qwen
    checkpoints are often padded to a multiple of 8/16; molecular token IDs may be
    assigned into those previously-unused padded rows. Those rows must be
    trainable, not frozen as legacy vocabulary.
    """

    tokenizer_len = int(tokenizer_len)
    original_vocab_size = int(original_vocab_size)
    if original_vocab_size <= 0:
        raise ValueError("original_vocab_size must be positive")
    if tokenizer_len < original_vocab_size:
        raise ValueError(
            f"tokenizer_len={tokenizer_len} is smaller than "
            f"original_vocab_size={original_vocab_size}"
        )

    in_emb = model.get_input_embeddings()
    model_vocab, dim = in_emb.weight.shape
    if original_vocab_size > model_vocab:
        raise ValueError(
            f"original_vocab_size={original_vocab_size} exceeds model embedding "
            f"rows={model_vocab}; use a checkpoint compatible with the old tokenizer"
        )

    out_emb = model.get_output_embeddings()

    if model_vocab != tokenizer_len:
        model.resize_token_embeddings(tokenizer_len)
        in_emb = model.get_input_embeddings()
        out_emb = model.get_output_embeddings()

    input_full_weight = in_emb.weight.detach().clone()
    if input_full_weight.size(0) != tokenizer_len:
        raise RuntimeError(
            f"resize_token_embeddings produced {input_full_weight.size(0)} input rows, "
            f"expected {tokenizer_len}"
        )
    if out_emb is not None and hasattr(out_emb, "weight"):
        output_full_weight = out_emb.weight.detach().clone()
    else:
        output_full_weight = input_full_weight.detach().clone()
    if output_full_weight.size(0) != tokenizer_len:
        raise RuntimeError(
            f"resize_token_embeddings produced {output_full_weight.size(0)} output rows, "
            f"expected {tokenizer_len}"
        )

    old_input_weight = input_full_weight[:original_vocab_size, :]
    new_input_init = input_full_weight[original_vocab_size:tokenizer_len, :]
    split_emb = SplitEmbedding(old_input_weight, new_input_init).to(
        device=in_emb.weight.device,
        dtype=in_emb.weight.dtype,
    )
    model.set_input_embeddings(split_emb)

    old_output_weight = output_full_weight[:original_vocab_size, :]
    new_output_init = output_full_weight[original_vocab_size:tokenizer_len, :]
    split_head = SplitLMHead(old_output_weight, new_output_init, bias=False).to(
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
    )
    model.lm_head = split_head

    def _get_output_embeddings():
        return model.lm_head

    model.get_output_embeddings = _get_output_embeddings
    if hasattr(model, "config"):
        model.config.vocab_size = split_emb.num_embeddings
    return model


def build_optimizer_for_split(
    model: torch.nn.Module,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
) -> optim.Optimizer:
    split_emb = model.get_input_embeddings()
    if not isinstance(split_emb, SplitEmbedding):
        raise TypeError(f"expected SplitEmbedding, got {type(split_emb).__name__}")

    out_emb = model.get_output_embeddings()
    new_table_param = split_emb.new_emb.weight
    new_head_param = out_emb.new_head.weight if isinstance(out_emb, SplitLMHead) else None
    base_params = []
    for _, param in model.named_parameters():
        if not param.requires_grad or param is new_table_param:
            continue
        if new_head_param is not None and param is new_head_param:
            continue
        base_params.append(param)

    param_groups = [{"params": base_params, "lr": lr, "weight_decay": weight_decay}]
    no_decay_new = [new_table_param]
    if new_head_param is not None:
        no_decay_new.append(new_head_param)
    param_groups.append({"params": no_decay_new, "lr": lr, "weight_decay": 0.0})
    return optim.AdamW(param_groups)
