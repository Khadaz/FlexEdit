#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Add clean logP/TPSA decrease requests to a curated GRPO prompt pool.

Use the matched train and validation inputs for the base pool and the SFT
supplement. The supplement is converted to prompt-only records with the
specified mode and strict-threshold proportions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


VERSION = "flex_edit_grpo_mix"
# Keep the original hash namespace to reproduce saved split order.
RANKING_NAMESPACE = "controlled_mixes_v28_grpo_205_clean_qed_balanced"

GRPO_FORBIDDEN_KEYS = {
    "input",
    "output",
    "target",
    "chosen",
    "rejected",
    "chosen_response",
    "rejected_response",
    "chosen_target",
    "rejected_target",
    "target_canonical",
    "target_smiles",
    "target_props",
    "chosen_canonical",
    "rejected_canonical",
    "preference_id",
    "rejected_props_delta",
}

TASK205_SIGNATURES = {
    "logP:decrease:0|TPSA:decrease:0",
    "TPSA:decrease:0|logP:decrease:0",
    "logP:decrease:0.5|TPSA:decrease:10",
    "TPSA:decrease:10|logP:decrease:0.5",
}

MODES = ("hard_scaffold", "flexible_scaffold", "no_scaffold")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src_dir", type=Path, required=True, help="Curated GRPO train/valid directory.")
    ap.add_argument("--supp_dir", type=Path, required=True, help="Clean SFT supplement train/valid directory.")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--train_add", type=int, default=8000)
    ap.add_argument("--valid_add", type=int, default=700)
    ap.add_argument("--target_hard", type=float, default=0.225)
    ap.add_argument("--target_flexible", type=float, default=0.475)
    ap.add_argument("--target_no", type=float, default=0.300)
    ap.add_argument("--strict_ratio", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--progress_every", type=int, default=100000)
    return ap.parse_args()


def log(msg: str) -> None:
    print(f"[{VERSION}] {msg}", flush=True)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON in {path}:{line_no}: {exc}") from exc


def dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stable_hash(*parts: Any, length: int = 16) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:length]


def entity_smiles(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("canonical_smiles") or value.get("canonical") or value.get("smiles") or value.get("raw") or "")
    return str(value or "")


def source_smiles(row: dict[str, Any]) -> str:
    return entity_smiles(row.get("source"))


def scaffold_smiles(row: dict[str, Any]) -> str:
    return entity_smiles(row.get("scaffold"))


def objective_signature(row: dict[str, Any]) -> str:
    return str(row.get("objective_signature") or "")


def constraint_mode(row: dict[str, Any]) -> str:
    mode = row.get("constraint_mode")
    if mode is None and isinstance(row.get("quality"), dict):
        mode = row["quality"].get("constraint_mode")
    if mode not in MODES:
        return "hard_scaffold"
    return str(mode)


def is_task205(row: dict[str, Any]) -> bool:
    return objective_signature(row) in TASK205_SIGNATURES


def is_strict_task205(row: dict[str, Any]) -> bool:
    objectives = row.get("reward_objectives") or row.get("objectives") or []
    for obj in objectives:
        if not isinstance(obj, dict):
            continue
        try:
            if float(obj.get("threshold", 0.0) or 0.0) > 0.0:
                return True
        except Exception:
            continue
    sig = objective_signature(row)
    return ":0.5" in sig or ":10" in sig


def row_rank(row: dict[str, Any], seed: int, split: str, namespace: str) -> str:
    return stable_hash(
        RANKING_NAMESPACE,
        namespace,
        split,
        seed,
        row.get("case_row_id") or "",
        row.get("prompt_id") or "",
        source_smiles(row),
        objective_signature(row),
        constraint_mode(row),
        length=32,
    )


def target_mode_counts(total: int, hard: float, flex: float, no: float) -> dict[str, int]:
    hard_n = int(round(total * hard))
    flex_n = int(round(total * flex))
    no_n = total - hard_n - flex_n
    return {"hard_scaffold": hard_n, "flexible_scaffold": flex_n, "no_scaffold": no_n}


def normalize_scaffold_meta_for_mode(row: dict[str, Any], mode: str) -> dict[str, Any]:
    meta = copy.deepcopy(row.get("scaffold_meta") or {})
    meta["constraint_mode"] = mode
    if mode == "no_scaffold":
        if scaffold_smiles(row):
            meta.setdefault("diagnostic_scaffold", scaffold_smiles(row))
        meta["scaffold_type"] = "not_provided"
        meta["scaffold_required"] = False
        meta["scaffold_preferred"] = False
    elif mode == "flexible_scaffold":
        meta["scaffold_required"] = False
        meta["scaffold_preferred"] = True
        meta.setdefault("scaffold_type", "preferred")
    else:
        meta["scaffold_required"] = True
        meta["scaffold_preferred"] = False
    return meta


def clean_provenance(row: dict[str, Any], *, split: str, source_path: Path, line_no: int, rank: int) -> dict[str, Any]:
    clean_meta = row.get("clean_205_positive_sft", row.get("clean_205_positive_sft_v1"))
    if not isinstance(clean_meta, dict):
        clean_meta = {}
    return {
        "created_by": Path(__file__).name,
        "version": VERSION,
        "source_kind": "clean_205_positive_sft_supplement",
        "source_file": source_path.name,
        "source_line_no": line_no,
        "source_split": split,
        "source_case_row_id": row.get("case_row_id"),
        "source_prompt_id": row.get("prompt_id"),
        "source_pair_id": row.get("pair_id"),
        "selection_rank": rank,
        "clean_205_component": clean_meta.get("component"),
        "clean_205_selection_reason": clean_meta.get("selection_reason"),
        "conversion": "sft_positive_to_grpo_prompt_only",
    }


def to_grpo_prompt_row(row: dict[str, Any], *, split: str, source_path: Path, line_no: int, rank: int) -> dict[str, Any]:
    mode = constraint_mode(row)
    objectives = copy.deepcopy(row.get("reward_objectives") or row.get("objectives") or [])
    prompt = str(row.get("prompt") or row.get("input") or "")
    variant = stable_hash("task205_grpo", split, row.get("prompt_id") or "", rank, source_smiles(row), objective_signature(row), mode)
    out = {
        "version": VERSION,
        "task": row.get("task") or "edit_grpo_multi",
        "global_split": split,
        "case_row_id": stable_hash("case", variant),
        "case_id": stable_hash("case_id", variant),
        "prompt_id": stable_hash("prompt", variant),
        "prompt": prompt,
        "source": copy.deepcopy(row.get("source")),
        "scaffold": "" if mode == "no_scaffold" else scaffold_smiles(row),
        "scaffold_meta": normalize_scaffold_meta_for_mode(row, mode),
        "objectives": objectives,
        "reward_objectives": copy.deepcopy(objectives),
        "objective_signature": objective_signature(row),
        "num_objectives": int(row.get("num_objectives") or len(objectives) or 2),
        "constraint_mode": mode,
        "difficulty": "hard" if is_strict_task205(row) else "soft",
        "benchmark_flags": copy.deepcopy(row.get("benchmark_flags") or {}),
        "quality": {
            "constraint_mode": mode,
            "source_kind": "clean_205_positive_sft_supplement",
            "clean_positive_prompt": True,
            "is_task205_clean_grpo_supplement": True,
        },
        "controlled_mix_version": VERSION,
        "controlled_mix_component": "task205_clean_grpo_prompt_supplement",
        "provenance": clean_provenance(row, split=split, source_path=source_path, line_no=line_no, rank=rank),
    }
    for key in GRPO_FORBIDDEN_KEYS:
        out.pop(key, None)
    return out


def select_supplement_rows(
    path: Path,
    *,
    split: str,
    target_n: int,
    seed: int,
    mode_targets: dict[str, int],
    strict_ratio: float,
    progress_every: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
    available = Counter()
    loaded = 0
    for line_no, row in read_jsonl(path):
        loaded += 1
        if loaded % progress_every == 0:
            log(f"supp {split}: loaded={loaded}")
        if not is_task205(row):
            continue
        mode = constraint_mode(row)
        hardness = "strict" if is_strict_task205(row) else "soft"
        available[(mode, hardness)] += 1
        groups[mode][hardness].append((line_no, row))
    for mode in MODES:
        for hardness in ("strict", "soft"):
            groups[mode][hardness].sort(key=lambda item: row_rank(item[1], seed, split, f"supp|{mode}|{hardness}"))

    selected: list[tuple[int, dict[str, Any], str, str]] = []
    used: set[str] = set()
    shortages = Counter()
    target_cells: dict[tuple[str, str], int] = {}
    for mode in MODES:
        mode_n = mode_targets.get(mode, 0)
        strict_n = int(round(mode_n * strict_ratio))
        soft_n = mode_n - strict_n
        target_cells[(mode, "strict")] = strict_n
        target_cells[(mode, "soft")] = soft_n

    def take(mode: str, hardness: str, n: int) -> int:
        taken = 0
        bucket = groups[mode][hardness]
        while bucket and taken < n:
            line_no, row = bucket.pop(0)
            key = stable_hash("selected", split, line_no, row.get("prompt_id"), source_smiles(row), objective_signature(row), mode)
            if key in used:
                continue
            used.add(key)
            selected.append((line_no, row, mode, hardness))
            taken += 1
        return taken

    for (mode, hardness), target in target_cells.items():
        got = take(mode, hardness, target)
        if got < target:
            shortages[(mode, hardness)] = target - got

    # Fill within the same mode first, then globally by mode deficits.
    for (mode, hardness), shortage in list(shortages.items()):
        if shortage <= 0:
            continue
        other = "soft" if hardness == "strict" else "strict"
        got = take(mode, other, shortage)
        shortages[(mode, hardness)] -= got

    def current_mode_counts() -> Counter:
        out = Counter()
        for _line_no, _row, mode, _hardness in selected:
            out[mode] += 1
        return out

    while len(selected) < target_n:
        cur = current_mode_counts()
        mode_order = sorted(MODES, key=lambda m: (cur[m] - mode_targets.get(m, 0), m))
        progressed = False
        for mode in mode_order:
            for hardness in ("strict", "soft"):
                if take(mode, hardness, 1):
                    progressed = True
                    break
            if progressed:
                break
        if not progressed:
            break

    selected = selected[:target_n]
    out_rows = [
        to_grpo_prompt_row(row, split=split, source_path=path, line_no=line_no, rank=i)
        for i, (line_no, row, _mode, _hardness) in enumerate(selected, 1)
    ]
    stats = {
        "loaded": loaded,
        "available_by_mode_hardness": {f"{mode}|{hardness}": available[(mode, hardness)] for mode in MODES for hardness in ("strict", "soft")},
        "requested": target_n,
        "selected": len(out_rows),
        "target_by_mode": mode_targets,
        "target_cells": {f"{mode}|{hardness}": n for (mode, hardness), n in sorted(target_cells.items())},
        "shortages_after_first_pass": {f"{mode}|{hardness}": n for (mode, hardness), n in sorted(shortages.items()) if n},
        "selected_by_mode": dict(Counter(constraint_mode(r) for r in out_rows)),
        "selected_by_hardness": dict(Counter("strict" if is_strict_task205(r) else "soft" for r in out_rows)),
        "selected_by_signature": dict(Counter(objective_signature(r) for r in out_rows)),
        "selected_by_mode_signature": dict(Counter(f"{constraint_mode(r)}||{objective_signature(r)}" for r in out_rows)),
    }
    return out_rows, stats


def write_grpo_split(base_path: Path, supp_path: Path, out_path: Path, *, split: str, target_add: int, args: argparse.Namespace) -> dict[str, Any]:
    mode_targets = target_mode_counts(target_add, args.target_hard, args.target_flexible, args.target_no)
    supplement, supp_stats = select_supplement_rows(
        supp_path,
        split=split,
        target_n=target_add,
        seed=args.seed,
        mode_targets=mode_targets,
        strict_ratio=args.strict_ratio,
        progress_every=args.progress_every,
    )
    base_rows = []
    base_stats = Counter()
    base_205 = Counter()
    for i, (_line_no, row) in enumerate(read_jsonl(base_path), 1):
        if i % args.progress_every == 0:
            log(f"base grpo {split}: loaded={i}")
        for key in GRPO_FORBIDDEN_KEYS:
            row.pop(key, None)
        base_rows.append(row)
        base_stats["rows"] += 1
        if is_task205(row):
            base_205[constraint_mode(row)] += 1
    all_rows = base_rows + supplement
    all_rows.sort(key=lambda row: row_rank(row, args.seed, split, "v28_all_rows"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for row in all_rows:
            out.write(dumps(row) + "\n")
    final_205 = Counter()
    final_205_sig = Counter()
    for row in all_rows:
        if is_task205(row):
            final_205[constraint_mode(row)] += 1
            final_205_sig[objective_signature(row)] += 1
    return {
        "base_rows": base_stats["rows"],
        "supplement_rows": len(supplement),
        "output_rows": len(all_rows),
        "base_205_by_mode": dict(base_205),
        "final_205_by_mode": dict(final_205),
        "final_205_by_signature": dict(final_205_sig),
        "supplement": supp_stats,
    }


def validate_grpo(path: Path) -> dict[str, Any]:
    stats = Counter()
    bad_examples = []
    for line_no, row in read_jsonl(path):
        stats["rows"] += 1
        if not row.get("prompt"):
            stats["missing_prompt"] += 1
            bad_examples.append([line_no, "missing_prompt"])
        for key in GRPO_FORBIDDEN_KEYS:
            if key in row:
                stats[f"forbidden_{key}"] += 1
                bad_examples.append([line_no, f"forbidden_{key}"])
        if constraint_mode(row) == "no_scaffold":
            prompt = str(row.get("prompt") or "")
            if "Preferred core scaffold" in prompt or "Scaffold with attachment points" in prompt:
                stats["no_scaffold_prompt_contains_scaffold"] += 1
                bad_examples.append([line_no, "no_scaffold_prompt_contains_scaffold"])
            if row.get("scaffold") not in ("", None):
                stats["no_scaffold_nonempty_scaffold"] += 1
                bad_examples.append([line_no, "no_scaffold_nonempty_scaffold"])
        if len(bad_examples) > 20:
            break
    return {"stats": dict(stats), "bad_examples": bad_examples[:20]}


def main() -> None:
    args = parse_args()
    ratio_sum = args.target_hard + args.target_flexible + args.target_no
    if abs(ratio_sum - 1.0) > 1e-6:
        raise SystemExit(f"Mode ratios must sum to 1.0, got {ratio_sum}")
    splits = (("train", args.train_add), ("valid", args.valid_add))
    for directory in (args.src_dir, args.supp_dir):
        if directory.resolve() == args.out_dir.resolve():
            raise SystemExit("Input directories and output directory must differ.")
        for split, _ in splits:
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
    summary: dict[str, Any] = {"version": VERSION, "splits": {}, "validation": {}}
    for split, target_add in splits:
        log(f"Building GRPO {split}")
        filename = f"{split}.jsonl"
        dest = args.out_dir / filename
        summary["splits"][split] = write_grpo_split(
            args.src_dir / filename,
            args.supp_dir / filename,
            dest,
            split=split,
            target_add=target_add,
            args=args,
        )
        summary["validation"][split] = validate_grpo(dest)
    write_json(args.out_dir / "summary.json", summary)
    log(f"Wrote train and validation files to {args.out_dir}")


if __name__ == "__main__":
    main()
