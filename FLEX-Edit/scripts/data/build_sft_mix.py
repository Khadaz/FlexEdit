#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge curated edit examples with successful QED-increase edits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


VERSION = "flex_edit_sft_mix"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base_dir", type=Path, required=True, help="Curated SFT train/valid directory.")
    ap.add_argument("--supplement_dir", type=Path, required=True, help="Successful QED edits, with train/valid files.")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--progress_every", type=int, default=100000)
    return ap.parse_args()


def log(msg: str) -> None:
    print(f"[{VERSION}] {msg}", flush=True)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                yield line_no, json.loads(line)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def objective_signature(row: dict[str, Any]) -> str:
    return str(row.get("objective_signature") or "")


def constraint_mode(row: dict[str, Any]) -> str:
    mode = row.get("constraint_mode")
    if mode is None and isinstance(row.get("quality"), dict):
        mode = row["quality"].get("constraint_mode")
    return str(mode or "hard_scaffold")


def source_qed_bin(value: Any) -> str:
    try:
        x = float(value)
    except Exception:
        return "missing"
    if x < 0.50:
        return "<0.50"
    if x < 0.70:
        return "0.50-0.70"
    if x < 0.75:
        return "0.70-0.75"
    if x < 0.80:
        return "0.75-0.80"
    if x < 0.85:
        return "0.80-0.85"
    if x < 0.90:
        return "0.85-0.90"
    return ">=0.90"


def delta_qed_bin(value: Any) -> str:
    try:
        x = float(value)
    except Exception:
        return "missing"
    if x <= 0:
        return "<=0"
    if x <= 0.02:
        return "(0,0.02]"
    if x <= 0.05:
        return "(0.02,0.05]"
    if x <= 0.08:
        return "(0.05,0.08]"
    if x <= 0.10:
        return "(0.08,0.10]"
    if x <= 0.15:
        return "(0.10,0.15]"
    if x <= 0.20:
        return "(0.15,0.20]"
    return ">0.20"


def summarize_qed_row(row: dict[str, Any], counters: dict[str, Counter]) -> None:
    sig = objective_signature(row)
    if "QED:increase" not in sig:
        return
    mode = constraint_mode(row)
    metrics = row.get("metrics") or row.get("objective_eval") or {}
    source_qed = metrics.get("source_qed")
    delta_qed = metrics.get("delta_qed")
    if source_qed is None and isinstance(row.get("source"), dict):
        source_qed = (row.get("source") or {}).get("props", {}).get("QED")
    counters["qed_by_signature"][sig] += 1
    counters["qed_by_mode"][mode] += 1
    counters["qed_by_signature_mode"][f"{sig}||{mode}"] += 1
    counters["qed_source_bin"][source_qed_bin(source_qed)] += 1
    counters["qed_delta_bin"][delta_qed_bin(delta_qed)] += 1


def write_merged_sft(base_path: Path, supplement_path: Path, out_path: Path, split: str, progress_every: int) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    counters: dict[str, Counter] = {
        "base_qed_by_signature": Counter(),
        "supplement_qed_by_signature": Counter(),
        "final_qed_by_signature": Counter(),
        "qed_by_signature": Counter(),
        "qed_by_mode": Counter(),
        "qed_by_signature_mode": Counter(),
        "qed_source_bin": Counter(),
        "qed_delta_bin": Counter(),
    }
    seen_pairs: set[tuple[str, str]] = set()
    with out_path.open("w", encoding="utf-8") as out:
        for i, (_line_no, row) in enumerate(read_jsonl(base_path), 1):
            if i % progress_every == 0:
                log(f"merge {split} base rows={i}")
            stats["base_rows"] += 1
            pair = (str(row.get("input") or row.get("prompt") or ""), str(row.get("output") or ""))
            seen_pairs.add(pair)
            sig = objective_signature(row)
            if "QED:increase" in sig:
                counters["base_qed_by_signature"][sig] += 1
                counters["final_qed_by_signature"][sig] += 1
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        for i, (_line_no, row) in enumerate(read_jsonl(supplement_path), 1):
            if i % progress_every == 0:
                log(f"merge {split} supplement rows={i}")
            row = dict(row)
            pair = (str(row.get("input") or row.get("prompt") or ""), str(row.get("output") or ""))
            if pair in seen_pairs:
                stats["supplement_duplicate_input_output_skipped"] += 1
                continue
            seen_pairs.add(pair)
            stats["supplement_rows"] += 1
            sig = objective_signature(row)
            counters["supplement_qed_by_signature"][sig] += 1
            counters["final_qed_by_signature"][sig] += 1
            row["controlled_mix_version"] = VERSION
            row["controlled_mix_component"] = "qed_increase_supplement"
            summarize_qed_row(row, counters)
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    stats["total_rows"] = stats["base_rows"] + stats["supplement_rows"]
    return {
        **dict(stats),
        **{name: dict(counter.most_common()) for name, counter in counters.items()},
    }


def main() -> None:
    args = parse_args()
    splits = ("train", "valid")
    for directory in (args.base_dir, args.supplement_dir):
        if directory.resolve() == args.out_dir.resolve():
            raise SystemExit("Input directories and output directory must differ.")
        for split in splits:
            path = directory / f"{split}.jsonl"
            if not path.is_file():
                raise SystemExit(f"Missing input: {path}")
    if args.dry_run:
        log("Found train and validation files for both inputs.")
        return
    if not args.overwrite:
        for name in ("train.jsonl", "valid.jsonl", "summary.json"):
            if (args.out_dir / name).exists():
                raise SystemExit(f"Output exists: {args.out_dir / name}")
    summary: dict[str, Any] = {"version": VERSION, "splits": {}}
    for split in splits:
        filename = f"{split}.jsonl"
        summary["splits"][split] = write_merged_sft(
            args.base_dir / filename,
            args.supplement_dir / filename,
            args.out_dir / filename,
            split,
            args.progress_every,
        )
    write_json(args.out_dir / "summary.json", summary)
    log(f"Wrote train and validation files to {args.out_dir}")


if __name__ == "__main__":
    main()
