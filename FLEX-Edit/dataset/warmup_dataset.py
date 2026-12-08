# -*- coding: utf-8 -*-
"""Datasets for molecular warmup.

The loaders filter by split, pack whole SMILES and text records, and shard
records across distributed ranks and dataloader workers. Text CSV files use
an explicit `text` column.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd
import torch
from torch.utils.data import IterableDataset, get_worker_info


SMILES_KEYS = ["smiles", "SMILES", "canonical_smiles", "canonical_SMILES"]
TEXT_KEYS = ["text", "TEXT", "content"]
SMILES_EXTS = {".csv", ".jsonl", ".txt", ".smi"}
TEXT_EXTS = {".jsonl", ".txt", ".csv"}


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(raw_path: str | Path, base_dir: str | Path) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    if path.exists():
        return str(path)
    candidate = Path(base_dir) / path
    if candidate.exists():
        return str(candidate)
    for parent in Path(base_dir).parents:
        candidate = parent / path
        if candidate.exists():
            return str(candidate)
    return str(path)


def list_warmup_files(root: str | None, exts: set[str]) -> list[str]:
    if not root:
        return []
    base = Path(root)
    if not base.exists():
        return []
    return sorted(str(p) for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _norm_split(value: Any) -> str:
    s = str(value or "unknown").strip().lower()
    if s in {"", "nan", "none", "null"}:
        return "unknown"
    if s in {"validation", "val"}:
        return "valid"
    return s if s in {"train", "valid", "test"} else "unknown"


def _infer_split_from_path(path: str | Path) -> str:
    """Infer split from path components without matching substrings like pretrain."""

    p = Path(path)
    parts = [x.lower() for x in p.parts]
    if any(x in {"train", "training"} for x in parts):
        return "train"
    if any(x in {"val", "valid", "validation"} for x in parts):
        return "valid"
    if any(x == "test" for x in parts):
        return "test"
    name = p.name.lower()
    if name.startswith(("train_", "train.")):
        return "train"
    if name.startswith(("val_", "valid_", "validation_", "val.", "valid.")):
        return "valid"
    if name.startswith(("test_", "test.")):
        return "test"
    return "unknown"


def _record_split(value: Any, path: str | Path) -> str:
    rec_split = _norm_split(value)
    if rec_split != "unknown":
        return rec_split
    return _infer_split_from_path(path)


def _split_allowed(split: str, wanted: str, include_unknown: bool) -> bool:
    if split == wanted:
        return True
    return include_unknown and split == "unknown" and wanted == "train"


def _shard_keep(index: int, shard_id: int, num_shards: int) -> bool:
    return num_shards <= 1 or index % num_shards == shard_id


def get_rank_worker_shard() -> tuple[int, int]:
    rank = int(os.environ.get("RANK", "0") or 0)
    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    worker = get_worker_info()
    worker_id = 0 if worker is None else worker.id
    num_workers = 1 if worker is None else worker.num_workers
    return rank * num_workers + worker_id, max(1, world * num_workers)


def iter_smiles_records(
    files: Sequence[str],
    *,
    split: str = "train",
    include_unknown_split: bool = True,
    smiles_key: str = "smiles",
    csv_chunksize: int = 20000,
    shard_id: int = 0,
    num_shards: int = 1,
    cycle: bool = False,
    shuffle_files: bool = True,
    shuffle_within_chunk: bool = True,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    rng = random.Random(seed + 17 * shard_id)
    files = list(files)
    record_i = 0
    while True:
        if shuffle_files and len(files) > 1:
            rng.shuffle(files)
        yielded_any = False
        for fp in files:
            path = Path(fp)
            suffix = path.suffix.lower()
            path_split = _infer_split_from_path(path)
            if suffix == ".csv":
                for chunk in pd.read_csv(path, chunksize=csv_chunksize):
                    col = next((c for c in [smiles_key] + SMILES_KEYS if c in chunk.columns), None)
                    if col is None:
                        raise ValueError(f"CSV {fp} has no SMILES column")
                    if shuffle_within_chunk and len(chunk) > 1:
                        chunk = chunk.sample(frac=1.0, random_state=rng.randrange(1_000_000_000))
                    for _, row in chunk.iterrows():
                        rec_split = _record_split(row.get("set", path_split), path)
                        if not _split_allowed(rec_split, split, include_unknown_split):
                            continue
                        smi = str(row.get(col, "")).strip()
                        if not smi or smi.lower() == "nan":
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"smiles": smi, "split": rec_split, "source": str(row.get("source", "")), "source_file": fp}
                        record_i += 1
            elif suffix == ".jsonl":
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        rec_split = _record_split(obj.get("set", obj.get("split", path_split)), path)
                        if not _split_allowed(rec_split, split, include_unknown_split):
                            continue
                        smi = next((str(obj.get(k, "")).strip() for k in [smiles_key] + SMILES_KEYS if str(obj.get(k, "")).strip()), "")
                        if not smi:
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"smiles": smi, "split": rec_split, "source": str(obj.get("source", "")), "source_file": fp}
                        record_i += 1
            elif suffix in {".txt", ".smi"}:
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        smi = line.strip()
                        if not smi:
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"smiles": smi, "split": path_split, "source": "", "source_file": fp}
                        record_i += 1
        if not cycle:
            break
        if not yielded_any:
            raise RuntimeError("No SMILES records yielded; check split/filter settings")


def iter_text_records(
    files: Sequence[str],
    *,
    text_key: str = "text",
    csv_chunksize: int = 20000,
    shard_id: int = 0,
    num_shards: int = 1,
    cycle: bool = False,
    shuffle_files: bool = True,
    shuffle_within_chunk: bool = True,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    rng = random.Random(seed + 31 * shard_id)
    files = list(files)
    record_i = 0
    while True:
        if shuffle_files and len(files) > 1:
            rng.shuffle(files)
        yielded_any = False
        for fp in files:
            path = Path(fp)
            suffix = path.suffix.lower()
            path_split = _infer_split_from_path(path)
            if suffix == ".jsonl":
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        txt = next((str(obj.get(k, "")).strip() for k in [text_key] + TEXT_KEYS if str(obj.get(k, "")).strip()), "")
                        if not txt:
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"text": txt, "split": _record_split(obj.get("set", obj.get("split", path_split)), path), "source": str(obj.get("source", "")), "bucket": str(obj.get("bucket", "")), "source_file": fp}
                        record_i += 1
            elif suffix == ".txt":
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        txt = line.strip()
                        if not txt:
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"text": txt, "split": path_split, "source": "", "bucket": "", "source_file": fp}
                        record_i += 1
            elif suffix == ".csv":
                for chunk in pd.read_csv(path, chunksize=csv_chunksize):
                    col = next((c for c in [text_key] + TEXT_KEYS if c in chunk.columns), None)
                    if col is None:
                        raise ValueError(f"Text CSV {fp} has no text column; refusing silent skip")
                    if shuffle_within_chunk and len(chunk) > 1:
                        chunk = chunk.sample(frac=1.0, random_state=rng.randrange(1_000_000_000))
                    for _, row in chunk.iterrows():
                        txt = str(row.get(col, "")).strip()
                        if not txt or txt.lower() == "nan":
                            continue
                        if _shard_keep(record_i, shard_id, num_shards):
                            yielded_any = True
                            yield {"text": txt, "split": _record_split(row.get("set", path_split), path), "source": str(row.get("source", "")), "bucket": str(row.get("bucket", "")), "source_file": fp}
                        record_i += 1
        if not cycle:
            break
        if not yielded_any:
            raise RuntimeError("No text records yielded; check text files")


def iter_jsonl_records(
    files: Sequence[str],
    *,
    shard_id: int = 0,
    num_shards: int = 1,
    cycle: bool = False,
    shuffle_files: bool = True,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    rng = random.Random(seed + 43 * shard_id)
    files = list(files)
    record_i = 0
    while True:
        if shuffle_files and len(files) > 1:
            rng.shuffle(files)
        yielded_any = False
        for fp in files:
            with Path(fp).open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        record_i += 1
                        continue
                    if _shard_keep(record_i, shard_id, num_shards):
                        yielded_any = True
                        yield obj
                    record_i += 1
        if not cycle:
            break
        if not yielded_any:
            raise RuntimeError("No JSONL records yielded; check files and shard settings")


def _weighted_choice_index(rng: random.Random, weights: Sequence[float]) -> int:
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("Sampling weights must sum to a positive value")
    threshold = rng.random() * total
    acc = 0.0
    for i, weight in enumerate(weights):
        acc += float(weight)
        if threshold <= acc:
            return i
    return len(weights) - 1


def _shuffle_buffer(
    records: Iterator[dict[str, Any]],
    *,
    rng: random.Random,
    buffer_size: int,
) -> Iterator[dict[str, Any]]:
    if buffer_size <= 1:
        yield from records
        return
    buffer: list[dict[str, Any]] = []
    for item in records:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        idx = rng.randrange(len(buffer))
        yield buffer[idx]
        buffer[idx] = item
    while buffer:
        idx = rng.randrange(len(buffer))
        yield buffer.pop(idx)


class WarmupPackedDataset(IterableDataset):
    """Infinite packed CLM stream that preserves sample boundaries."""

    def __init__(
        self,
        smiles_files: Sequence[str],
        text_files: Sequence[str],
        tokenizer: Any,
        max_len: int = 512,
        split: str = "train",
        include_unknown_split: bool = True,
        smiles_token_ratio: float = 0.7,
        smiles_start: str = "<SMILES>",
        smiles_end: str = "</SMILES>",
        text_start: str = "<TXT>",
        text_end: str = "</TXT>",
        eos_token: str = "</s>",
        text_key: str = "text",
        smiles_key: str = "smiles",
        csv_chunksize: int = 20000,
        seed: int = 42,
        shuffle_files: bool = True,
        shuffle_within_chunk: bool = True,
        mask_after_eos_k: int = 16,
        mask_cross_domain_only: bool = True,
    ):
        super().__init__()
        if not smiles_files:
            raise ValueError("WarmupPackedDataset requires at least one SMILES file")
        if not text_files:
            raise ValueError("WarmupPackedDataset requires at least one text file")
        if not (0.0 < smiles_token_ratio < 1.0):
            raise ValueError("smiles_token_ratio must be in (0, 1)")
        self.smiles_files = list(smiles_files)
        self.text_files = list(text_files)
        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.split = split
        self.include_unknown_split = include_unknown_split
        self.smiles_token_ratio = float(smiles_token_ratio)
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.text_start = text_start
        self.text_end = text_end
        self.eos_token = eos_token
        self.text_key = text_key
        self.smiles_key = smiles_key
        self.csv_chunksize = int(csv_chunksize)
        self.seed = int(seed)
        self.shuffle_files = bool(shuffle_files)
        self.shuffle_within_chunk = bool(shuffle_within_chunk)
        self.mask_after_eos_k = int(mask_after_eos_k)
        self.mask_cross_domain_only = bool(mask_cross_domain_only)
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_id is None:
            ids = tokenizer(eos_token, add_special_tokens=False)["input_ids"]
            if not ids:
                raise ValueError("Cannot determine eos token id")
            self.eos_id = ids[-1]
        self.stats = Counter()

    def _encode_smiles(self, smiles: str) -> list[int]:
        return self.tokenizer(f"{self.smiles_start}{smiles}{self.smiles_end}", add_special_tokens=False)["input_ids"]

    def _encode_text(self, text: str) -> list[int]:
        return self.tokenizer(f"{self.text_start}{text}{self.text_end}", add_special_tokens=False)["input_ids"]

    def _make_sample(self, payload: list[int], domain: int) -> tuple[list[int], list[int]] | None:
        ids = payload + [self.eos_id]
        if len(ids) > self.max_len:
            self.stats["dropped_overlength_smiles" if domain == 1 else "dropped_overlength_text"] += 1
            return None
        return ids, [domain] * len(ids)

    def _labels_with_masks(self, ids: list[int], domains: list[int]) -> list[int]:
        labels = ids.copy()
        if self.mask_after_eos_k <= 0:
            return labels
        for i, tok_id in enumerate(ids[:-1]):
            if tok_id != self.eos_id:
                continue
            if self.mask_cross_domain_only and domains[i] == domains[i + 1]:
                continue
            for j in range(1, self.mask_after_eos_k + 1):
                if i + j < len(labels):
                    labels[i + j] = -100
        return labels

    def __iter__(self) -> Iterator[dict[str, Any]]:
        shard_id, num_shards = get_rank_worker_shard()
        seed = self.seed + 1009 * shard_id
        smiles_iter = iter_smiles_records(
            self.smiles_files,
            split=self.split,
            include_unknown_split=self.include_unknown_split,
            smiles_key=self.smiles_key,
            csv_chunksize=self.csv_chunksize,
            shard_id=shard_id,
            num_shards=num_shards,
            cycle=True,
            shuffle_files=self.shuffle_files,
            shuffle_within_chunk=self.shuffle_within_chunk,
            seed=seed,
        )
        text_iter = iter_text_records(
            self.text_files,
            text_key=self.text_key,
            csv_chunksize=self.csv_chunksize,
            shard_id=shard_id,
            num_shards=num_shards,
            cycle=True,
            shuffle_files=self.shuffle_files,
            shuffle_within_chunk=self.shuffle_within_chunk,
            seed=seed,
        )
        buffer_ids: list[int] = []
        buffer_domains: list[int] = []
        smiles_tokens = 0
        text_tokens = 0

        def choose_domain() -> str:
            total = smiles_tokens + text_tokens + 1e-9
            return "smiles" if smiles_tokens / total < self.smiles_token_ratio else "text"

        while True:
            domain_name = choose_domain()
            if domain_name == "smiles":
                rec = next(smiles_iter)
                encoded = self._encode_smiles(rec["smiles"])
                sample = self._make_sample(encoded, 1)
                if sample is None:
                    continue
                payload, domains = sample
                smiles_tokens += len(payload)
            else:
                rec = next(text_iter)
                encoded = self._encode_text(rec["text"])
                sample = self._make_sample(encoded, 2)
                if sample is None:
                    continue
                payload, domains = sample
                text_tokens += len(payload)

            if buffer_ids and len(buffer_ids) + len(payload) > self.max_len:
                yield {
                    "input_ids": buffer_ids,
                    "attention_mask": [1] * len(buffer_ids),
                    "labels": self._labels_with_masks(buffer_ids, buffer_domains),
                }
                buffer_ids, buffer_domains = [], []
            buffer_ids.extend(payload)
            buffer_domains.extend(domains)
            if len(buffer_ids) == self.max_len:
                yield {
                    "input_ids": buffer_ids,
                    "attention_mask": [1] * len(buffer_ids),
                    "labels": self._labels_with_masks(buffer_ids, buffer_domains),
                }
                buffer_ids, buffer_domains = [], []


class WarmupManifestMixDataset(IterableDataset):
    """Infinite warmup stream driven by train/valid/test mix manifests.

    The mix can combine CLM streams and response-only JSONL tasks in the same
    packed block. Packing is sample-boundary safe: a single source/response
    sample is either added whole to the current block or skipped if it exceeds
    `max_len`; it is never split across blocks.
    """

    def __init__(
        self,
        mix_manifest: str | Path,
        tokenizer: Any,
        max_len: int = 512,
        split: str | None = None,
        include_unknown_split: bool = False,
        text_key: str = "text",
        smiles_key: str = "smiles",
        csv_chunksize: int = 20000,
        seed: int = 42,
        shuffle_files: bool = True,
        shuffle_within_chunk: bool = True,
        shuffle_buffer_size: int = 4096,
        mask_after_eos_k: int = 16,
        smiles_start: str = "<SMILES>",
        smiles_end: str = "</SMILES>",
        text_start: str = "<TXT>",
        text_end: str = "</TXT>",
        eos_token: str = "</s>",
    ):
        super().__init__()
        self.mix_manifest_path = Path(mix_manifest)
        self.mix_manifest = _load_json(self.mix_manifest_path)
        self.manifest_dir = self.mix_manifest_path.parent
        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.split = split or str(self.mix_manifest.get("split") or "train")
        self.include_unknown_split = bool(include_unknown_split)
        self.text_key = text_key
        self.smiles_key = smiles_key
        self.csv_chunksize = int(csv_chunksize)
        self.seed = int(seed)
        self.shuffle_files = bool(shuffle_files)
        self.shuffle_within_chunk = bool(shuffle_within_chunk)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.mask_after_eos_k = int(mask_after_eos_k)
        self.smiles_start = smiles_start
        self.smiles_end = smiles_end
        self.text_start = text_start
        self.text_end = text_end
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_id is None:
            ids = tokenizer(eos_token, add_special_tokens=False)["input_ids"]
            if not ids:
                raise ValueError("Cannot determine eos token id")
            self.eos_id = ids[-1]

        entries = []
        for raw_entry in self.mix_manifest.get("entries", []):
            entry = dict(raw_entry)
            entry_split = str(entry.get("split") or self.split)
            if entry_split != self.split:
                continue
            weight = float(entry.get("sampling_weight", 0.0) or 0.0)
            if weight <= 0:
                continue
            if not entry.get("task"):
                raise ValueError(f"Mix manifest entry has no task: {entry}")
            if not entry.get("path"):
                raise ValueError(f"Mix manifest entry has no path: {entry}")
            entry["_resolved_path"] = _resolve_path(entry["path"], self.manifest_dir)
            entry["_weight"] = weight
            entries.append(entry)
        if not entries:
            raise ValueError(f"No usable entries for split={self.split} in {self.mix_manifest_path}")
        self.entries = entries
        self.weights = [float(e["_weight"]) for e in entries]
        self.stats = Counter()
        self.manifest_summary = {
            "mode": "manifest_mix",
            "mix_manifest": str(self.mix_manifest_path),
            "split": self.split,
            "entries": [
                {
                    "task": e.get("task"),
                    "path": e.get("_resolved_path"),
                    "sampling_weight": e.get("_weight"),
                    "loss_mode": e.get("loss_mode"),
                    "estimated_records": e.get("estimated_records"),
                }
                for e in entries
            ],
        }

    def _encode_clm(self, text: str, task: str) -> dict[str, Any] | None:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] + [self.eos_id]
        if not ids:
            return None
        if len(ids) > self.max_len:
            self.stats[f"dropped_overlength_{task}"] += 1
            return None
        return {"input_ids": ids, "labels": ids.copy(), "task": task}

    def _encode_response_only(self, item: dict[str, Any], task: str) -> dict[str, Any] | None:
        prompt = str(item.get("input", "")).strip()
        output = str(item.get("output", "")).strip()
        if not prompt or not output:
            self.stats[f"dropped_missing_input_output_{task}"] += 1
            return None
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = self.tokenizer(output, add_special_tokens=False)["input_ids"] + [self.eos_id]
        ids = prompt_ids + target_ids
        if len(ids) > self.max_len:
            self.stats[f"dropped_overlength_{task}"] += 1
            return None
        labels = [-100] * len(prompt_ids) + target_ids
        return {"input_ids": ids, "labels": labels, "task": task}

    def _iter_smiles_lm(self, entry: dict[str, Any], shard_id: int, num_shards: int, seed: int) -> Iterator[dict[str, Any]]:
        manifest_path = Path(entry["_resolved_path"])
        manifest = _load_json(manifest_path)
        split_entries = manifest.get("splits", {}).get(self.split, [])
        if not split_entries:
            raise ValueError(f"SMILES manifest {manifest_path} has no split={self.split}")
        files = [_resolve_path(x["path"], manifest_path.parent) for x in split_entries if x.get("path")]
        if not files:
            raise ValueError(f"SMILES manifest {manifest_path} split={self.split} has no files")
        smiles_key = str(split_entries[0].get("smiles_column") or self.smiles_key)
        reader_reqs = manifest.get("reader_requirements", {})
        include_unknown = bool(reader_reqs.get("allow_unknown_split_train", self.include_unknown_split))
        records = iter_smiles_records(
            files,
            split=self.split,
            include_unknown_split=include_unknown,
            smiles_key=smiles_key,
            csv_chunksize=self.csv_chunksize,
            shard_id=shard_id,
            num_shards=num_shards,
            cycle=True,
            shuffle_files=self.shuffle_files,
            shuffle_within_chunk=self.shuffle_within_chunk,
            seed=seed,
        )
        for rec in records:
            sample = self._encode_clm(f"{self.smiles_start}{rec['smiles']}{self.smiles_end}", "smiles_lm")
            if sample is not None:
                yield sample

    def _iter_text_clm(self, entry: dict[str, Any], shard_id: int, num_shards: int, seed: int) -> Iterator[dict[str, Any]]:
        manifest_path = Path(entry["_resolved_path"])
        manifest = _load_json(manifest_path)
        split_entries = manifest.get("splits", {}).get(self.split, [])
        if not split_entries:
            raise ValueError(f"Text manifest {manifest_path} has no split={self.split}")

        group_files: dict[str, list[str]] = {}
        for split_entry in split_entries:
            path = split_entry.get("path")
            if not path:
                continue
            groups = split_entry.get("source_groups_sample") or ["other"]
            for group in groups:
                group_files.setdefault(str(group), []).append(_resolve_path(path, manifest_path.parent))
        if not group_files:
            raise ValueError(f"Text manifest {manifest_path} split={self.split} has no files")

        source_weights = manifest.get("source_weights", {})
        groups = sorted(group_files)
        weights = [float(source_weights.get(g, 1.0) or 0.0) for g in groups]
        if sum(weights) <= 0:
            weights = [1.0] * len(groups)
        rng = random.Random(seed + 197)
        group_iters = {
            g: iter_text_records(
                group_files[g],
                text_key=self.text_key,
                csv_chunksize=self.csv_chunksize,
                shard_id=shard_id,
                num_shards=num_shards,
                cycle=True,
                shuffle_files=self.shuffle_files,
                shuffle_within_chunk=self.shuffle_within_chunk,
                seed=seed + 8191 * i,
            )
            for i, g in enumerate(groups)
        }
        while True:
            group = groups[_weighted_choice_index(rng, weights)]
            rec = next(group_iters[group])
            sample = self._encode_clm(f"{self.text_start}{rec['text']}{self.text_end}", "text_clm")
            if sample is not None:
                sample["source_group"] = group
                yield sample

    def _iter_response_task(self, entry: dict[str, Any], shard_id: int, num_shards: int, seed: int) -> Iterator[dict[str, Any]]:
        task = str(entry["task"])
        records = iter_jsonl_records(
            [entry["_resolved_path"]],
            shard_id=shard_id,
            num_shards=num_shards,
            cycle=True,
            shuffle_files=False,
            seed=seed,
        )
        records = _shuffle_buffer(records, rng=random.Random(seed + 991), buffer_size=self.shuffle_buffer_size)
        for item in records:
            item_split = str(item.get("split") or self.split)
            if item_split != self.split:
                continue
            sample = self._encode_response_only(item, task)
            if sample is not None:
                yield sample

    def _iter_materialized_clm(self, entry: dict[str, Any], shard_id: int, num_shards: int, seed: int) -> Iterator[dict[str, Any]]:
        task = str(entry["task"])
        records = iter_jsonl_records(
            [entry["_resolved_path"]],
            shard_id=shard_id,
            num_shards=num_shards,
            cycle=True,
            shuffle_files=False,
            seed=seed,
        )
        records = _shuffle_buffer(records, rng=random.Random(seed + 1499), buffer_size=self.shuffle_buffer_size)
        for item in records:
            item_split = str(item.get("split") or self.split)
            if item_split != self.split:
                continue
            text = str(item.get("input", "")).strip()
            if not text:
                self.stats[f"dropped_missing_input_{task}"] += 1
                continue
            sample = self._encode_clm(text, task)
            if sample is not None:
                yield sample

    def _make_entry_iter(self, entry: dict[str, Any], shard_id: int, num_shards: int, seed: int) -> Iterator[dict[str, Any]]:
        task = str(entry["task"])
        if task == "smiles_lm":
            return self._iter_smiles_lm(entry, shard_id, num_shards, seed)
        if task == "text_clm":
            return self._iter_text_clm(entry, shard_id, num_shards, seed)
        if str(entry.get("loss_mode") or "").lower() == "clm":
            return self._iter_materialized_clm(entry, shard_id, num_shards, seed)
        return self._iter_response_task(entry, shard_id, num_shards, seed)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        shard_id, num_shards = get_rank_worker_shard()
        seed = self.seed + 1009 * shard_id
        rng = random.Random(seed)
        entry_iters = [
            self._make_entry_iter(entry, shard_id, num_shards, seed + 32771 * i)
            for i, entry in enumerate(self.entries)
        ]
        buffer_ids: list[int] = []
        buffer_labels: list[int] = []
        task_counts: Counter[str] = Counter()

        while True:
            entry_idx = _weighted_choice_index(rng, self.weights)
            sample = next(entry_iters[entry_idx])
            ids = sample["input_ids"]
            labels = sample["labels"]
            task = str(sample.get("task") or self.entries[entry_idx].get("task") or "unknown")
            if len(ids) != len(labels):
                self.stats[f"dropped_bad_label_length_{task}"] += 1
                continue
            if len(ids) > self.max_len:
                self.stats[f"dropped_overlength_{task}"] += 1
                continue
            if buffer_ids and len(buffer_ids) + len(ids) > self.max_len:
                yield {
                    "input_ids": buffer_ids,
                    "attention_mask": [1] * len(buffer_ids),
                    "labels": buffer_labels,
                    "task_counts": dict(task_counts),
                }
                buffer_ids, buffer_labels, task_counts = [], [], Counter()
            labels = labels.copy()
            if buffer_ids and self.mask_after_eos_k > 0:
                for i in range(min(self.mask_after_eos_k, len(labels))):
                    labels[i] = -100
            buffer_ids.extend(ids)
            buffer_labels.extend(labels)
            task_counts[task] += 1
            self.stats[f"sampled_{task}"] += 1
            if len(buffer_ids) == self.max_len:
                yield {
                    "input_ids": buffer_ids,
                    "attention_mask": [1] * len(buffer_ids),
                    "labels": buffer_labels,
                    "task_counts": dict(task_counts),
                }
                buffer_ids, buffer_labels, task_counts = [], [], Counter()


@dataclass
class WarmupPadCollator:
    pad_id: int
    pad_to_length: int | None = None

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_max_len = max(len(x["input_ids"]) for x in batch)
        max_len = int(self.pad_to_length) if self.pad_to_length is not None else batch_max_len
        if batch_max_len > max_len:
            raise ValueError(f"batch sequence length {batch_max_len} exceeds pad_to_length={max_len}")
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            n = len(item["input_ids"])
            pad_n = max_len - n
            input_ids.append(item["input_ids"] + [self.pad_id] * pad_n)
            attention_mask.append(item["attention_mask"] + [0] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
