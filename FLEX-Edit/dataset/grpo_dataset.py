# -*- coding: utf-8 -*-
"""Prompt-only GRPO dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from utils.train_io import bos_token, build_prompt_for_template


class ChemEditGRPODataset(Dataset):
    def __init__(
        self,
        jsonl_files: list[str] | str,
        tokenizer: Any,
        max_prompt_len: int = 900,
        wrap_prompt: bool = True,
        drop_overlength: bool = True,
        prompt_template: str = "legacy",
        add_bos: bool = True,
        system_prompt: str | None = None,
    ):
        self.files = [jsonl_files] if isinstance(jsonl_files, str) else list(jsonl_files)
        self.tokenizer = tokenizer
        self.max_prompt_len = max_prompt_len
        self.wrap_prompt = wrap_prompt
        self.drop_overlength = drop_overlength
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt
        self.bos = bos_token(tokenizer, add_bos=add_bos)
        self.records: list[dict[str, Any]] = []
        self.stats = {"loaded": 0, "kept": 0, "bad_json": 0, "missing_fields": 0, "dropped_overlength": 0}
        self._load()

    @staticmethod
    def _constraint_mode(item: dict[str, Any]) -> str:
        mode = item.get("constraint_mode")
        if mode is None and isinstance(item.get("quality"), dict):
            mode = item["quality"].get("constraint_mode")
        mode = str(mode or "hard_scaffold").strip()
        return mode if mode else "hard_scaffold"

    @staticmethod
    def _scaffold_type(item: dict[str, Any], constraint_mode: str) -> str:
        if item.get("scaffold_type"):
            return str(item["scaffold_type"])
        for container_name in ("scaffold_meta", "scaffold"):
            container = item.get(container_name)
            if isinstance(container, dict) and container.get("scaffold_type"):
                return str(container["scaffold_type"])
        if constraint_mode == "no_scaffold":
            return "not_provided"
        if constraint_mode == "flexible_scaffold":
            return "murcko_no_attachment_preferred"
        return "attachment_required"

    @staticmethod
    def _has_scaffold(item: dict[str, Any]) -> bool:
        scaffold = item.get("scaffold")
        if isinstance(scaffold, dict):
            return bool(scaffold.get("canonical") or scaffold.get("smiles") or scaffold.get("raw"))
        if scaffold:
            return True
        scaffold_meta = item.get("scaffold_meta")
        if isinstance(scaffold_meta, dict):
            return bool(scaffold_meta.get("canonical") or scaffold_meta.get("smiles") or scaffold_meta.get("raw"))
        return False

    def _prompt_text(self, prompt: str) -> str:
        if not self.wrap_prompt:
            return self.bos + prompt
        return self.bos + build_prompt_for_template(
            prompt,
            prompt_template=self.prompt_template,
            system_prompt=self.system_prompt,
            add_assistant_prefix=True,
        )

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]

    def _load(self) -> None:
        for path in self.files:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(path)
            with p.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    self.stats["loaded"] += 1
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        self.stats["bad_json"] += 1
                        continue
                    constraint_mode = self._constraint_mode(item)
                    missing_required_scaffold = constraint_mode == "hard_scaffold" and not self._has_scaffold(item)
                    if not item.get("prompt") or not item.get("source") or not item.get("objectives") or missing_required_scaffold:
                        self.stats["missing_fields"] += 1
                        continue
                    if self.drop_overlength and len(self._ids(self._prompt_text(item["prompt"]))) > self.max_prompt_len:
                        self.stats["dropped_overlength"] += 1
                        continue
                    item["_source_file"] = str(p)
                    item["_line_no"] = line_no
                    self.records.append(item)
                    self.stats["kept"] += 1
        print(f"Loaded ChemEditGRPODataset: kept={self.stats['kept']} stats={self.stats}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.records[idx]
        ids = self._ids(self._prompt_text(item["prompt"]))[: self.max_prompt_len]
        constraint_mode = self._constraint_mode(item)
        meta = {
            "case_row_id": item.get("case_row_id"),
            "prompt_id": item.get("prompt_id"),
            "constraint_mode": constraint_mode,
            "scaffold_type": self._scaffold_type(item, constraint_mode),
            "source": item.get("source"),
            "scaffold": item.get("scaffold"),
            "scaffold_meta": item.get("scaffold_meta", {}),
            "objectives": item.get("objectives", []),
            "reward_objectives": item.get("reward_objectives") or item.get("objectives", []),
            "objective_signature": item.get("objective_signature"),
            "num_objectives": item.get("num_objectives"),
            "difficulty": item.get("difficulty"),
            "benchmark_flags": item.get("benchmark_flags", {}),
            "raw_prompt": item.get("prompt"),
        }
        return {"prompt_input_ids": ids, "prompt_attention_mask": [1] * len(ids), "meta": meta}


@dataclass
class GRPOPromptCollator:
    pad_id: int
    padding_side: str = "left"

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if self.padding_side not in {"left", "right"}:
            raise ValueError(f"padding_side must be 'left' or 'right', got {self.padding_side!r}")
        max_len = max(len(x["prompt_input_ids"]) for x in batch)
        ids, attn = [], []
        for x in batch:
            n = len(x["prompt_input_ids"])
            pad_n = max_len - n
            if self.padding_side == "left":
                ids.append([self.pad_id] * pad_n + x["prompt_input_ids"])
                attn.append([0] * pad_n + x["prompt_attention_mask"])
            else:
                ids.append(x["prompt_input_ids"] + [self.pad_id] * pad_n)
                attn.append(x["prompt_attention_mask"] + [0] * pad_n)
        return {
            "prompt_input_ids": torch.tensor(ids, dtype=torch.long),
            "prompt_attention_mask": torch.tensor(attn, dtype=torch.long),
            "meta": [x["meta"] for x in batch],
        }
