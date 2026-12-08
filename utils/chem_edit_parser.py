# -*- coding: utf-8 -*-
"""Parsing helpers for molecular-edit generations."""

from __future__ import annotations

import re
from typing import Any

SMILES_TAG_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", re.DOTALL)
SMI_TOKEN_RE = re.compile(r"<smi:(.*?)>", re.DOTALL)


def denormalize_smi_tokens(text: str) -> str:
    """Collapse tokenizer-internal ``<smi:...>`` pieces back to plain SMILES.

    ``SmilesAwareTokenizer.decode`` normally handles this when a complete
    ``<SMILES>...</SMILES>`` span is present. This extra normalization keeps the
    parser robust for generated text decoded by a plain HF tokenizer, or for
    partially-normalized text emitted by older eval code.
    """

    def fix_span(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "<smi:" not in inner:
            return match.group(0)
        return "<SMILES>" + SMI_TOKEN_RE.sub(lambda m: m.group(1), inner) + "</SMILES>"

    return SMILES_TAG_RE.sub(fix_span, text or "")


def extract_smiles_tags(text: str) -> list[str]:
    text = denormalize_smi_tokens(text or "")
    return [m.group(1).strip() for m in SMILES_TAG_RE.finditer(text)]


def clean_generated_text_for_report(text: str) -> str:
    """Return a compact display string for eval reports.

    Evaluation uses the first complete ``<SMILES>...</SMILES>`` span. Reports
    should show the same span without generation tail tokens such as repeated
    ``<|endoftext|>`` padding.
    """

    text = denormalize_smi_tokens(text or "").strip()
    match = SMILES_TAG_RE.search(text)
    if match is None:
        return text
    return f"<SMILES>{match.group(1).strip()}</SMILES>"


def parse_generated_smiles(text_or_ids: Any, tokenizer: Any | None = None) -> tuple[str | None, dict[str, Any]]:
    """Extract the first generated `<SMILES>...</SMILES>` span.

    If token ids are passed, a tokenizer with `decode` is required.
    """
    if isinstance(text_or_ids, str):
        raw_text = text_or_ids
    else:
        if tokenizer is None:
            raise ValueError("tokenizer is required when parsing generated ids")
        raw_text = tokenizer.decode(text_or_ids, skip_special_tokens=False)

    text = denormalize_smi_tokens(raw_text)
    tags = extract_smiles_tags(text)
    info = {
        "format_valid": bool(tags),
        "failure_reason": None,
        "multi_output": len(tags) > 1,
        "num_smiles_tags": len(tags),
        "raw_text": raw_text,
    }
    if text != raw_text:
        info["normalized_text"] = text
    if not tags:
        info["failure_reason"] = "format_invalid"
        return None, info
    cand = tags[0].strip()
    if not cand:
        info["format_valid"] = False
        info["failure_reason"] = "empty_smiles"
        return None, info
    return cand, info
