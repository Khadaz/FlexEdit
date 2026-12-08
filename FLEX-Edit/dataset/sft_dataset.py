# -*- coding: utf-8 -*-
"""Supervised molecular-editing dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from utils.train_io import bos_token, build_prompt_for_template, eos_token


class ChemEditSFTDataset(Dataset):
    def __init__(
        self,
        jsonl_files: list[str] | str,
        tokenizer: Any,
        max_len: int = 1024,
        drop_overlength: bool = True,
        prompt_template: str = "legacy",
        add_bos: bool = True,
        system_prompt: str | None = None,
    ):
        self.files = [jsonl_files] if isinstance(jsonl_files, str) else list(jsonl_files)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.drop_overlength = drop_overlength
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt
        self.bos = bos_token(tokenizer, add_bos=add_bos)
        self.eos = eos_token(tokenizer)
        self.records: list[dict[str, Any]] = []
        self.stats = {"loaded": 0, "kept": 0, "bad_json": 0, "missing_input_output": 0, "dropped_overlength": 0}
        self._load()

    def _encode_len(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])

    def _prompt_text(self, instruction: str) -> str:
        return self.bos + build_prompt_for_template(
            instruction,
            prompt_template=self.prompt_template,
            system_prompt=self.system_prompt,
            add_assistant_prefix=True,
        )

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
                    if not item.get("input") or not item.get("output"):
                        self.stats["missing_input_output"] += 1
                        continue
                    prompt_text = self._prompt_text(item["input"])
                    target_text = item["output"] + self.eos
                    if self.drop_overlength and self._encode_len(prompt_text + target_text) > self.max_len:
                        self.stats["dropped_overlength"] += 1
                        continue
                    item["_source_file"] = str(p)
                    item["_line_no"] = line_no
                    self.records.append(item)
                    self.stats["kept"] += 1
        print(f"Loaded ChemEditSFTDataset: kept={self.stats['kept']} stats={self.stats}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.records[idx]
        prompt_text = self._prompt_text(item["input"])
        target_text = item["output"] + self.eos
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False, truncation=False)["input_ids"]
        target_ids = self.tokenizer(target_text, add_special_tokens=False, truncation=False)["input_ids"]
        input_ids = (prompt_ids + target_ids)[: self.max_len]
        labels = ([-100] * len(prompt_ids) + target_ids)[: self.max_len]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = max_len - n
            input_ids.append(x["input_ids"] + [self.pad_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
