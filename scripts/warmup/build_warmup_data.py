#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare manifests and structural examples for molecular warmup."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.warmup.warmup_data_utils import (  # noqa: E402
    RDKIT_IMPORT_ERROR,
    SMILES_EXTS,
    TEXT_EXTS,
    attachment_scaffold,
    classify_text_source,
    compute_descriptors,
    count_csv_rows_estimate,
    count_csv_set_splits,
    csv_columns,
    descriptor_output,
    find_column,
    hash_split,
    infer_split_from_path,
    iter_smiles_rows,
    iter_text_rows,
    list_files,
    load_smiles_tokenizer,
    norm_split,
    qstats,
    stable_float,
    token_len,
    validate_complete_molecule,
    write_json,
    write_jsonl,
)

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


VERSION = "molecular_warmup"
TASKS = ["randomized_to_canonical", "scaffold_extraction", "descriptor_prediction"]
DEFAULT_SOURCE_WEIGHTS = {
    "chembl_properties": 0.18,
    "chembl_assay": 0.18,
    "target_cards": 0.25,
    "target_rationale": 0.12,
    "chebi_wikidata": 0.10,
    "pubmed_high_score": 0.05,
    "ord_uspto": 0.07,
    "other": 0.05,
}
TRAIN_MIX_WEIGHTS = {
    "smiles_lm": 0.50,
    "randomized_to_canonical": 0.15,
    "scaffold_extraction": 0.15,
    "descriptor_prediction": 0.10,
    "text_clm": 0.10,
}


class CappedJsonlWriter:
    def __init__(self, path: Path, *, dry_run: bool = False):
        self.path = path
        self.dry_run = dry_run
        self.fh = None
        if not dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = path.open("w", encoding="utf-8")

    def write(self, row: dict[str, Any]) -> None:
        if self.fh is not None:
            self.fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def split_limit(args: argparse.Namespace, task: str, split: str) -> int:
    if split == "train":
        if task == "randomized_to_canonical":
            return int(args.max_randomized_train)
        if task == "scaffold_extraction":
            return int(args.max_scaffold_train)
        if task == "descriptor_prediction":
            return int(args.max_descriptor_train)
    if split == "valid":
        return int(args.max_valid_each_task)
    if split == "test":
        return int(args.max_test_each_task)
    return 0


def split_estimates_from_manifest(smiles_manifest: dict[str, Any]) -> dict[str, int]:
    estimates = {"train": 0, "valid": 0, "test": 0}
    for split, entries in smiles_manifest["splits"].items():
        total = 0
        for entry in entries:
            total += int(entry.get("num_rows_estimate") or 0)
        estimates[split] = total
    return estimates


def acceptance_probability(limit: int, estimate: int) -> float:
    if limit <= 0:
        return 0.0
    if estimate <= 0:
        return 1.0
    # Oversample by design so streaming fills early while still using a stable
    # hash gate instead of pure file-order truncation.
    return min(1.0, max(0.02, float(limit) * 20.0 / float(estimate)))


def deterministic_random_smiles(mol: Any, canonical: str, seed: int, per_mol: int = 1) -> list[str]:
    if Chem is None:
        return []
    n_atoms = mol.GetNumAtoms()
    outputs: list[str] = []
    seen = set()
    attempts = max(per_mol * 4, 4)
    for i in range(attempts):
        root = int(stable_float(seed, canonical, "random_root", i) * max(1, n_atoms))
        try:
            smi = Chem.MolToSmiles(mol, canonical=False, rootedAtAtom=root, isomericSmiles=True)
        except Exception:
            continue
        if smi and smi not in seen:
            seen.add(smi)
            outputs.append(smi)
        if len(outputs) >= per_mol:
            break
    if not outputs:
        outputs = [canonical]
    return outputs[:per_mol]


def infer_text_file_split(path: Path, seed: int) -> tuple[str, str]:
    path_split = infer_split_from_path(path)
    if path_split != "unknown":
        return path_split, "path"
    return hash_split(str(path), seed=seed), "stable_hash_file"


def build_smiles_manifest(args: argparse.Namespace, warnings_rows: list[dict[str, Any]]) -> dict[str, Any]:
    files = list_files(args.warmup_smiles_dir, SMILES_EXTS)
    manifest: dict[str, Any] = {
        "version": VERSION,
        "task": "smiles_lm",
        "loss_mode": "clm",
        "description": "Streaming canonical SMILES LM data from original CSV files with explicit split filtering.",
        "splits": {"train": [], "valid": [], "test": []},
        "template": "<SMILES>{smiles}</SMILES>",
        "reader_requirements": {
            "must_filter_set_column": True,
            "must_not_truncate_smiles": True,
            "skip_if_token_len_gt_max_len": bool(args.skip_over_max_len),
            "allow_unknown_split_train": bool(args.allow_unknown_split_train),
        },
    }
    for fp in files:
        cols = csv_columns(fp) if fp.suffix.lower() == ".csv" else []
        smiles_col = find_column(cols, ["smiles", "SMILES", "canonical_smiles", "canonical_SMILES"]) if cols else None
        has_set = "set" in cols
        path_split = infer_split_from_path(fp)
        row_est = count_csv_rows_estimate(fp) if fp.suffix.lower() == ".csv" else None
        base = {
            "path": str(fp),
            "format": fp.suffix.lower().lstrip("."),
            "smiles_column": smiles_col,
            "split_column": "set" if has_set else None,
            "path_inferred_split": path_split,
            "num_rows_estimate": row_est,
        }
        if fp.suffix.lower() == ".csv" and smiles_col is None:
            warnings_rows.append({"severity": "warning", "code": "smiles_file_missing_smiles_column", "path": str(fp)})
            continue
        if has_set:
            set_counts = count_csv_set_splits(fp)
            base["set_counts"] = set_counts
            present_splits = [s for s in ["train", "valid", "test"] if set_counts.get(s, 0) > 0] or ["train", "valid", "test"]
            for split in present_splits:
                entry = dict(base)
                entry["set_filter"] = split
                if set_counts.get(split):
                    entry["num_rows_estimate"] = int(set_counts[split])
                manifest["splits"][split].append(entry)
        elif path_split in {"train", "valid", "test"}:
            entry = dict(base)
            entry["set_filter"] = path_split
            manifest["splits"][path_split].append(entry)
        elif args.allow_unknown_split_train:
            entry = dict(base)
            entry["set_filter"] = "unknown_as_train"
            manifest["splits"]["train"].append(entry)
            warnings_rows.append({"severity": "warning", "code": "unknown_smiles_split_added_to_train", "path": str(fp)})
        else:
            warnings_rows.append({"severity": "warning", "code": "unknown_smiles_split_excluded", "path": str(fp)})
    return manifest


def text_fields_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_groups = Counter(row.get("source_group", "other") for row in rows)
    split_counts = Counter(row.get("split", "unknown") for row in rows)
    token_lengths = [row["token_length"] for row in rows if row.get("token_length") is not None]
    char_lengths = [len(row.get("text", "")) for row in rows]
    return {
        "sampled_records": len(rows),
        "source_group_counts_sample": dict(source_groups),
        "split_counts_sample": dict(split_counts),
        "token_length_stats_sample": qstats(token_lengths),
        "char_length_stats_sample": qstats(char_lengths),
    }


def build_text_manifest(
    args: argparse.Namespace,
    tokenizer: Any,
    warnings_rows: list[dict[str, Any]],
    dropped_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    files = list_files(args.warmup_text_dir, TEXT_EXTS)
    manifest: dict[str, Any] = {
        "version": VERSION,
        "task": "text_clm",
        "loss_mode": "clm",
        "description": "Source-weighted chemistry text CLM manifest.",
        "splits": {"train": [], "valid": [], "test": []},
        "source_weights": dict(DEFAULT_SOURCE_WEIGHTS) if args.text_manifest_mode == "source_weighted" else {},
        "template": "<TXT>{text}</TXT>",
        "reader_requirements": {
            "csv_text_requires_text_column": True,
            "must_not_silently_skip_csv": True,
            "source_weighted_sampling": args.text_manifest_mode == "source_weighted",
            "include_text_csv": bool(args.include_text_csv),
        },
    }
    examples: list[dict[str, Any]] = []
    file_summaries: list[dict[str, Any]] = []
    for fp in tqdm(files, desc="text manifest", unit="file"):
        if fp.suffix.lower() == ".csv" and not args.include_text_csv:
            reason = "stats_csv_not_training_text" if "stats_out" in str(fp) else "text_csv_skipped_by_config"
            warnings_rows.append({"severity": "warning", "code": reason, "path": str(fp)})
            continue
        rows: list[dict[str, Any]] = []
        errors = Counter()
        for row in iter_text_rows(fp, include_text_csv=args.include_text_csv, max_records=args.max_text_file_scan_records):
            if row.get("_error"):
                code = row["_error"]
                errors[code] += 1
                severity = "warning"
                reason = code
                if code == "csv_missing_text_column" and "stats_out" in str(fp):
                    reason = "stats_csv_not_training_text"
                warnings_rows.append({"severity": severity, "code": reason, "path": str(fp)})
                continue
            text = row["text"].strip()
            if not text:
                errors["empty_text"] += 1
                continue
            text_toks = token_len(tokenizer, f"<TXT>{text}</TXT>")
            if text_toks > args.max_len:
                errors["text_over_max_len"] += 1
                if len(dropped_rows) < args.max_dropped_records:
                    dropped_rows.append({"kind": "text", "reason": "text_over_max_len", "source_file": str(fp), "token_length": text_toks})
                continue
            split = norm_split(row.get("split", "unknown"))
            split_strategy = "record"
            if split == "unknown":
                split, split_strategy = infer_text_file_split(fp, args.seed)
            meta = dict(row.get("meta") or {})
            if row.get("source"):
                meta["source"] = row.get("source")
            if row.get("bucket"):
                meta["bucket"] = row.get("bucket")
            group = classify_text_source(meta, fp)
            rows.append({"text": text, "split": split, "token_length": text_toks, "source_group": group})
            if len(examples) < args.num_examples:
                examples.append(
                    {
                        "version": VERSION,
                        "task": "text_clm",
                        "split": split,
                        "input": f"<TXT>{text}</TXT>",
                        "source_group": group,
                        "source_file": str(fp),
                    }
                )
        summary = text_fields_from_rows(rows)
        source_groups = sorted(summary["source_group_counts_sample"])
        split_counts = Counter(row["split"] for row in rows)
        for split in ["train", "valid", "test"]:
            if split_counts.get(split, 0) <= 0:
                continue
            manifest["splits"][split].append(
                {
                    "path": str(fp),
                    "format": fp.suffix.lower().lstrip("."),
                    "split": split,
                    "split_strategy": "record_or_path_or_stable_hash",
                    "estimated_records_sample": int(split_counts[split]),
                    "source_groups_sample": source_groups,
                    "text_keys": ["text", "content", "abstract", "description", "definition"],
                }
            )
        file_summaries.append({"path": str(fp), "errors": dict(errors), **summary})
    group_counter: Counter = Counter()
    for fs in file_summaries:
        group_counter.update(fs.get("source_group_counts_sample", {}))
    text_summary = {
        "files_scanned": len(files),
        "files_in_manifest": sum(len(v) for v in manifest["splits"].values()),
        "files_by_ext": dict(Counter(p.suffix.lower() for p in files)),
        "source_weights": manifest["source_weights"],
        "file_summaries_sample": file_summaries[:50],
        "source_group_counts_sample": dict(group_counter),
    }
    return manifest, examples, text_summary


def maybe_open_writers(out_dir: Path, dry_run: bool) -> dict[tuple[str, str], CappedJsonlWriter]:
    writers: dict[tuple[str, str], CappedJsonlWriter] = {}
    for task in TASKS:
        for split in ["train", "valid", "test"]:
            writers[(task, split)] = CappedJsonlWriter(out_dir / task / f"{split}.jsonl", dry_run=dry_run)
    return writers


def close_writers(writers: dict[tuple[str, str], CappedJsonlWriter]) -> None:
    for writer in writers.values():
        writer.close()


def task_full(counts: dict[tuple[str, str], int], args: argparse.Namespace, task: str, split: str) -> bool:
    return counts[(task, split)] >= split_limit(args, task, split)


def all_tasks_full(counts: dict[tuple[str, str], int], args: argparse.Namespace) -> bool:
    for task in TASKS:
        for split in ["train", "valid", "test"]:
            if not task_full(counts, args, task, split):
                return False
    return True


def maybe_write_example(examples: dict[str, list[dict[str, Any]]], task: str, row: dict[str, Any], limit: int) -> None:
    if len(examples[task]) < limit:
        examples[task].append(row)


def count_drop(counter: Counter, dropped_rows: list[dict[str, Any]], row: dict[str, Any], max_rows: int) -> None:
    reason = row.get("reason", "unknown")
    counter[reason] += 1
    if len(dropped_rows) < max_rows:
        dropped_rows.append(row)


def build_randomized_record(split: str, canonical: str, rand_smi: str, source_file: str, row_index: int) -> dict[str, Any]:
    return {
        "version": VERSION,
        "task": "randomized_to_canonical",
        "loss_mode": "response_only",
        "split": split,
        "input": (
            "Convert the randomized SMILES to canonical SMILES.\n"
            f"Randomized molecule:\n<SMILES>{rand_smi}</SMILES>\n\nCanonical molecule:"
        ),
        "output": f"<SMILES>{canonical}</SMILES>",
        "canonical_smiles": canonical,
        "random_smiles": rand_smi,
        "source": "warmup_smiles",
        "provenance": {"source_file": source_file, "row_index": row_index},
    }


def build_scaffold_record(split: str, canonical: str, scaffold: str, dummy_count: int, source_file: str, row_index: int) -> dict[str, Any]:
    return {
        "version": VERSION,
        "task": "scaffold_extraction",
        "loss_mode": "response_only",
        "split": split,
        "input": (
            "Extract the attachment-aware scaffold of the following molecule. Use dummy atom * to mark attachment points.\n"
            f"Molecule:\n<SMILES>{canonical}</SMILES>\n\nScaffold:"
        ),
        "output": f"<SMILES>{scaffold}</SMILES>",
        "canonical_smiles": canonical,
        "scaffold_smiles": scaffold,
        "dummy_atom_count": int(dummy_count),
        "source": "warmup_smiles",
        "provenance": {"source_file": source_file, "row_index": row_index},
    }


def build_descriptor_record(split: str, canonical: str, props: dict[str, Any], source_file: str, row_index: int) -> dict[str, Any]:
    return {
        "version": VERSION,
        "task": "descriptor_prediction",
        "loss_mode": "response_only",
        "split": split,
        "input": f"Predict basic molecular descriptors for the following molecule.\nMolecule:\n<SMILES>{canonical}</SMILES>\n\nDescriptors:",
        "output": descriptor_output(props),
        "canonical_smiles": canonical,
        "props": props,
        "source": "warmup_smiles",
        "provenance": {"source_file": source_file, "row_index": row_index},
    }


def record_token_length(tokenizer: Any, row: dict[str, Any]) -> int:
    return token_len(tokenizer, f"{row.get('input', '')}{row.get('output', '')}")


def build_derived_tasks(
    args: argparse.Namespace,
    tokenizer: Any,
    smiles_manifest: dict[str, Any],
    split_estimates: dict[str, int],
    out_dir: Path,
    dropped_rows: list[dict[str, Any]],
    warnings_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    writers = maybe_open_writers(out_dir, args.dry_run)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    candidate_counts: dict[tuple[str, str], int] = defaultdict(int)
    selected_canons: dict[tuple[str, str], set[str]] = defaultdict(set)
    dropped_by_task: dict[str, Counter] = {task: Counter() for task in TASKS}
    token_lengths: dict[str, list[int]] = defaultdict(list)
    dummy_counts: list[int] = []
    descriptor_values: dict[str, list[float]] = defaultdict(list)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_counts = Counter()
    set_column_usage = Counter()
    path_split_usage = Counter()
    molecule_drop_counts = Counter()

    accept_probs = {
        (task, split): acceptance_probability(split_limit(args, task, split), split_estimates.get(split, 0))
        for task in TASKS
        for split in ["train", "valid", "test"]
    }

    for build_split in ["test", "valid", "train"]:
        split_paths = sorted({Path(entry["path"]) for entry in smiles_manifest["splits"].get(build_split, [])})
        if not split_paths:
            warnings_rows.append({"severity": "warning", "code": "no_smiles_files_for_split", "split": build_split})
            continue
        pbar = tqdm(
            iter_smiles_rows(split_paths, allow_unknown_split_train=args.allow_unknown_split_train),
            desc=f"smiles derived {build_split}",
            unit="row",
        )
        for row in pbar:
            if row.get("_error"):
                count_drop(molecule_drop_counts, dropped_rows, {"kind": "smiles", "reason": row["_error"], **row}, args.max_dropped_records)
                continue
            split = row.get("split", "unknown")
            if split != build_split:
                continue
            split_counts[split] += 1
            set_column_usage["set_column" if row.get("split_column") else "path_or_unknown"] += 1
            path_split_usage[row.get("path_inferred_split", "unknown")] += 1
            if all(task_full(counts, args, task, split) for task in TASKS):
                break

            raw_smi = row["smiles"]
            v = validate_complete_molecule(
                raw_smi,
                min_heavy_atoms=args.min_heavy_atoms,
                max_heavy_atoms=args.max_heavy_atoms,
                allow_multicomponent=args.allow_multicomponent,
                allow_dummy=args.allow_dummy,
            )
            if not v["valid"]:
                count_drop(molecule_drop_counts, dropped_rows, {"kind": "molecule", "reason": v["failure_reason"], "raw_smiles": raw_smi, "source_file": row["source_file"], "row_index": row["row_index"]}, args.max_dropped_records)
                continue
            canonical = v["canonical_smiles"]
            mol = v["mol"]
            smi_toks = token_len(tokenizer, f"<SMILES>{canonical}</SMILES>")
            if args.skip_over_max_len and smi_toks > args.max_len:
                count_drop(molecule_drop_counts, dropped_rows, {"kind": "molecule", "reason": "smiles_over_max_len", "canonical_smiles": canonical, "token_length": smi_toks, "source_file": row["source_file"], "row_index": row["row_index"]}, args.max_dropped_records)
                continue

            for task in TASKS:
                if task_full(counts, args, task, split):
                    continue
                if split == "valid" and canonical in selected_canons[(task, "test")]:
                    dropped_by_task[task]["valid_test_canonical_overlap_excluded"] += 1
                    continue
                if split == "train" and (
                    canonical in selected_canons[(task, "valid")] or canonical in selected_canons[(task, "test")]
                ):
                    dropped_by_task[task]["train_holdout_canonical_overlap_excluded"] += 1
                    continue
                score = stable_float(args.seed, canonical, task, split)
                if score > accept_probs[(task, split)]:
                    continue
                if canonical in selected_canons[(task, split)]:
                    continue
                candidate_counts[(task, split)] += 1
                source_file = row["source_file"]
                row_index = int(row.get("row_index") or 0)
                out_row: dict[str, Any] | None = None

                if task == "randomized_to_canonical":
                    randoms = deterministic_random_smiles(mol, canonical, args.seed, args.random_smiles_per_mol)
                    rand_smi = randoms[0] if randoms else canonical
                    if token_len(tokenizer, f"<SMILES>{rand_smi}</SMILES>") > args.max_len:
                        dropped_by_task[task]["random_smiles_over_max_len"] += 1
                        continue
                    out_row = build_randomized_record(split, canonical, rand_smi, source_file, row_index)
                elif task == "scaffold_extraction":
                    scaf = attachment_scaffold(mol, max_dummy_atoms=6)
                    if not scaf["ok"]:
                        dropped_by_task[task][scaf.get("failure_reason") or "scaffold_generation_failed"] += 1
                        continue
                    scaffold = scaf["scaffold_smiles"]
                    if token_len(tokenizer, f"<SMILES>{scaffold}</SMILES>") > args.max_len:
                        dropped_by_task[task]["scaffold_over_max_len"] += 1
                        continue
                    out_row = build_scaffold_record(split, canonical, scaffold, int(scaf["dummy_atom_count"]), source_file, row_index)
                    dummy_counts.append(int(scaf["dummy_atom_count"]))
                elif task == "descriptor_prediction":
                    props = compute_descriptors(mol)
                    out_row = build_descriptor_record(split, canonical, props, source_file, row_index)
                    for key, value in props.items():
                        if isinstance(value, (int, float)):
                            descriptor_values[key].append(float(value))

                if out_row is None:
                    continue
                full_len = record_token_length(tokenizer, out_row)
                if args.skip_over_max_len and full_len > args.max_len:
                    dropped_by_task[task]["task_record_over_max_len"] += 1
                    continue
                selected_canons[(task, split)].add(canonical)
                counts[(task, split)] += 1
                token_lengths[task].append(full_len)
                writers[(task, split)].write(out_row)
                maybe_write_example(examples, task, out_row, args.num_examples)

            if sum(counts.values()) % 10000 == 0 and sum(counts.values()) > 0:
                pbar.set_postfix({f"{task[:4]}_{build_split[:2]}": counts[(task, build_split)] for task in TASKS})

    close_writers(writers)
    insufficient = []
    for task in TASKS:
        for split in ["train", "valid", "test"]:
            limit = split_limit(args, task, split)
            got = counts[(task, split)]
            if got < limit:
                insufficient.append({"task": task, "split": split, "target": limit, "actual": got})
                warnings_rows.append({"severity": "warning", "code": "task_insufficient_count", "task": task, "split": split, "target": limit, "actual": got})
    summary = {
        "counts_by_task_split": {task: {split: counts[(task, split)] for split in ["train", "valid", "test"]} for task in TASKS},
        "candidate_counts_by_task_split": {task: {split: candidate_counts[(task, split)] for split in ["train", "valid", "test"]} for task in TASKS},
        "acceptance_probabilities": {f"{task}:{split}": accept_probs[(task, split)] for task in TASKS for split in ["train", "valid", "test"]},
        "smiles_split_counts_seen": dict(split_counts),
        "set_column_usage_seen": dict(set_column_usage),
        "path_split_usage_seen": dict(path_split_usage),
        "molecule_dropped_reasons": dict(molecule_drop_counts),
        "dropped_reasons_by_task": {task: dict(counter) for task, counter in dropped_by_task.items()},
        "token_length_stats_by_task": {task: qstats(vals) for task, vals in token_lengths.items()},
        "dummy_atom_count_stats": qstats(dummy_counts),
        "descriptor_distribution_summary": {key: qstats(vals) for key, vals in descriptor_values.items()},
        "insufficient_counts": insufficient,
    }
    return summary, examples


def build_mix_manifest(out_dir: Path, split: str, derived_summary: dict[str, Any], smiles_manifest_path: Path, text_manifest_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    entries = []
    weights = dict(TRAIN_MIX_WEIGHTS)
    for task, weight in weights.items():
        if task == "smiles_lm":
            path = str(smiles_manifest_path)
            estimated = sum(entry.get("num_rows_estimate") or 0 for entry in json.loads(smiles_manifest_path.read_text(encoding="utf-8"))["splits"].get(split, [])) if smiles_manifest_path.exists() else None
            loss_mode = "clm"
        elif task == "text_clm":
            path = str(text_manifest_path)
            estimated = None
            loss_mode = "clm"
        else:
            path = str(out_dir / task / f"{split}.jsonl")
            estimated = derived_summary["counts_by_task_split"].get(task, {}).get(split, 0)
            loss_mode = "response_only"
        entries.append(
            {
                "task": task,
                "path": path,
                "loss_mode": loss_mode,
                "sampling_weight": weight,
                "split": split,
                "estimated_records": estimated,
                "max_len": args.max_len,
                "no_truncation_for_smiles": True,
                "packing_boundary_safe_required": True,
            }
        )
    return {"version": VERSION, "split": split, "created_at": now_iso(), "entries": entries}


def collect_smiles_lm_examples(args: argparse.Namespace, smiles_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    per_split_target = max(1, args.num_smiles_lm_examples // 3)
    for split in ["train", "valid", "test"]:
        split_paths = sorted({Path(entry["path"]) for entry in smiles_manifest["splits"].get(split, [])})
        got = 0
        for row in iter_smiles_rows(split_paths, allow_unknown_split_train=args.allow_unknown_split_train):
            if row.get("_error") or row.get("split") != split:
                continue
            v = validate_complete_molecule(
                row["smiles"],
                min_heavy_atoms=args.min_heavy_atoms,
                max_heavy_atoms=args.max_heavy_atoms,
                allow_multicomponent=args.allow_multicomponent,
                allow_dummy=args.allow_dummy,
            )
            if not v["valid"]:
                continue
            canonical = v["canonical_smiles"]
            payload = f"<SMILES>{canonical}</SMILES>"
            examples.append(
                {
                    "version": VERSION,
                    "task": "smiles_lm",
                    "loss_mode": "clm",
                    "split": split,
                    "input": payload,
                    "canonical_smiles": canonical,
                    "source": "warmup_smiles",
                    "provenance": {"source_file": row["source_file"], "row_index": row["row_index"]},
                }
            )
            got += 1
            if got >= per_split_target or len(examples) >= args.num_smiles_lm_examples:
                break
    return examples[: args.num_smiles_lm_examples]


def markdown_summary(payload: dict[str, Any]) -> str:
    derived = payload["derived_tasks"]
    lines = [
        "# Molecular warmup data summary",
        "",
        f"- ready_for_warmup: `{payload['readiness']['ready_for_warmup']}`",
        f"- generated_at: `{payload['generated_at']}`",
        f"- smiles_dir: `{payload['inputs']['warmup_smiles_dir']}`",
        f"- text_dir: `{payload['inputs']['warmup_text_dir']}`",
        f"- tokenizer_dir: `{payload['inputs']['tokenizer_dir']}`",
        "",
        "## Derived Task Counts",
        "",
        "| task | train | valid | test |",
        "|---|---:|---:|---:|",
    ]
    for task, counts in derived["counts_by_task_split"].items():
        lines.append(f"| {task} | {counts.get('train', 0)} | {counts.get('valid', 0)} | {counts.get('test', 0)} |")
    lines.extend(
        [
            "",
            "## SMILES Data",
            "",
            f"- files_scanned: {payload['smiles_data']['files_scanned']}",
            f"- split_counts_seen: `{payload['smiles_data']['split_counts_seen']}`",
            f"- molecule_dropped_reasons: `{payload['smiles_data']['molecule_dropped_reasons']}`",
            "",
            "## Text Manifest",
            "",
            f"- files_scanned: {payload['text_manifest']['files_scanned']}",
            f"- files_in_manifest: {payload['text_manifest']['files_in_manifest']}",
            f"- source_weights: `{payload['text_manifest']['source_weights']}`",
            "",
            "## Warnings",
            "",
        ]
    )
    if payload["warnings"]:
        for warning in payload["warnings"][:30]:
            lines.append(f"- `{warning.get('code')}`: {warning.get('path', warning.get('message', ''))}")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Recommended Next Steps",
            "",
            "- Use `manifests/train_mix_manifest.json` with the warmup trainer.",
            "- Keep no-truncation and boundary-safe packing in the trainer.",
            "- Run a short warmup run, then evaluate with the chemical sanity checks.",
        ]
    )
    return "\n".join(lines) + "\n"


def check_outputs_allowed(out_dir: Path, overwrite: bool) -> None:
    key_files = [
        out_dir / "manifests" / "smiles_lm_manifest.json",
        out_dir / "manifests" / "text_manifest.json",
        out_dir / "randomized_to_canonical" / "train.jsonl",
        out_dir / "scaffold_extraction" / "train.jsonl",
        out_dir / "descriptor_prediction" / "train.jsonl",
    ]
    existing = [p for p in key_files if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output files already exist; use --overwrite. First existing file: {existing[0]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build structural examples for molecular warmup.")
    parser.add_argument("--tokenizer_dir", required=True)
    parser.add_argument("--warmup_smiles_dir", required=True)
    parser.add_argument("--warmup_text_dir", required=True)
    parser.add_argument("--out_dir", default="inputs/warmup")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    parser.add_argument("--max_randomized_train", type=int, default=1_000_000)
    parser.add_argument("--max_scaffold_train", type=int, default=1_000_000)
    parser.add_argument("--max_descriptor_train", type=int, default=500_000)
    parser.add_argument("--max_valid_each_task", type=int, default=20_000)
    parser.add_argument("--max_test_each_task", type=int, default=20_000)
    parser.add_argument("--random_smiles_per_mol", type=int, default=1)

    parser.add_argument("--min_heavy_atoms", type=int, default=1)
    parser.add_argument("--max_heavy_atoms", type=int, default=100)
    parser.add_argument("--allow_multicomponent", action="store_true")
    parser.add_argument("--allow_dummy", action="store_true")
    parser.add_argument("--skip_over_max_len", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow_unknown_split_train", action="store_true")

    parser.add_argument("--text_manifest_mode", choices=["source_weighted", "raw_files_only"], default="source_weighted")
    parser.add_argument("--include_text_csv", action="store_true")
    parser.add_argument("--max_text_file_scan_records", type=int, default=50000)

    parser.add_argument("--build_functional_group_task", action="store_true")
    parser.add_argument("--materialize_smiles_lm_samples", action="store_true")
    parser.add_argument("--num_smiles_lm_examples", type=int, default=1000)
    parser.add_argument("--num_examples", type=int, default=100)
    parser.add_argument("--max_dropped_records", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    manifests_dir = out_dir / "manifests"
    reports_dir = out_dir / "reports"
    check_outputs_allowed(out_dir, args.overwrite)
    if RDKIT_IMPORT_ERROR is not None or Chem is None:
        raise RuntimeError(f"RDKit is required for warmup structural tasks: {RDKIT_IMPORT_ERROR}")

    tokenizer = load_smiles_tokenizer(args.tokenizer_dir)
    warnings_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []

    smiles_files = list_files(args.warmup_smiles_dir, SMILES_EXTS)
    text_files = list_files(args.warmup_text_dir, TEXT_EXTS)
    if not smiles_files:
        raise FileNotFoundError(f"No SMILES files found under {args.warmup_smiles_dir}")
    if not text_files:
        raise FileNotFoundError(f"No text files found under {args.warmup_text_dir}")

    smiles_manifest = build_smiles_manifest(args, warnings_rows)
    split_estimates = split_estimates_from_manifest(smiles_manifest)
    text_manifest, text_examples, text_summary = build_text_manifest(args, tokenizer, warnings_rows, dropped_rows)

    derived_summary, examples = build_derived_tasks(args, tokenizer, smiles_manifest, split_estimates, out_dir, dropped_rows, warnings_rows)

    if not args.dry_run:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        smiles_manifest_path = manifests_dir / "smiles_lm_manifest.json"
        text_manifest_path = manifests_dir / "text_manifest.json"
        write_json(smiles_manifest_path, smiles_manifest)
        write_json(text_manifest_path, text_manifest)
        for split in ["train", "valid", "test"]:
            mix = build_mix_manifest(out_dir, split, derived_summary, smiles_manifest_path, text_manifest_path, args)
            write_json(manifests_dir / f"{split}_mix_manifest.json", mix)
        write_jsonl(reports_dir / "examples_randomized_to_canonical.jsonl", examples.get("randomized_to_canonical", []))
        write_jsonl(reports_dir / "examples_scaffold_extraction.jsonl", examples.get("scaffold_extraction", []))
        write_jsonl(reports_dir / "examples_descriptor_prediction.jsonl", examples.get("descriptor_prediction", []))
        write_jsonl(reports_dir / "examples_text.jsonl", text_examples)
        smiles_lm_examples = collect_smiles_lm_examples(args, smiles_manifest)
        write_jsonl(reports_dir / "examples_smiles_lm.jsonl", smiles_lm_examples)
        if args.materialize_smiles_lm_samples:
            write_jsonl(out_dir / "smiles_lm" / "examples.jsonl", smiles_lm_examples)
        write_jsonl(reports_dir / "dropped_records.jsonl", dropped_rows)
        write_jsonl(reports_dir / "warnings.jsonl", warnings_rows)
    else:
        smiles_manifest_path = manifests_dir / "smiles_lm_manifest.json"
        text_manifest_path = manifests_dir / "text_manifest.json"

    blocking_issues = []
    for task, split_counts in derived_summary["counts_by_task_split"].items():
        if split_counts.get("train", 0) <= 0:
            blocking_issues.append({"code": "empty_train_task", "task": task})
    ready = not blocking_issues
    summary = {
        "version": VERSION,
        "generated_at": now_iso(),
        "dry_run": bool(args.dry_run),
        "inputs": {
            "warmup_smiles_dir": args.warmup_smiles_dir,
            "warmup_text_dir": args.warmup_text_dir,
            "tokenizer_dir": args.tokenizer_dir,
            "seed": args.seed,
            "max_len": args.max_len,
        },
        "smiles_data": {
            "files_scanned": len(smiles_files),
            "files_by_ext": dict(Counter(p.suffix.lower() for p in smiles_files)),
            "split_estimates_from_manifest": split_estimates,
            "split_counts_seen": derived_summary["smiles_split_counts_seen"],
            "set_column_usage_seen": derived_summary["set_column_usage_seen"],
            "path_split_usage_seen": derived_summary["path_split_usage_seen"],
            "molecule_dropped_reasons": derived_summary["molecule_dropped_reasons"],
        },
        "derived_tasks": derived_summary,
        "text_manifest": text_summary,
        "mix_manifest": {
            "train_weights": TRAIN_MIX_WEIGHTS,
            "valid_weights": TRAIN_MIX_WEIGHTS,
            "test_weights": TRAIN_MIX_WEIGHTS,
        },
        "warnings": warnings_rows,
        "readiness": {
            "ready_for_warmup": ready,
            "blocking_issues": blocking_issues,
            "recommended_next_steps": [
                "Use manifests/train_mix_manifest.json with the warmup trainer.",
                "Keep SMILES no-truncation and boundary-safe packing in the trainer.",
                "Run a warmup smoke test and chemical sanity checks before a full run.",
            ],
        },
        "outputs": {
            "smiles_lm_manifest": str(smiles_manifest_path),
            "text_manifest": str(text_manifest_path),
            "summary_json": str(reports_dir / "warmup_data_summary.json"),
            "summary_md": str(reports_dir / "warmup_data_summary.md"),
        },
    }

    if not args.dry_run:
        write_json(reports_dir / "warmup_data_summary.json", summary)
        (reports_dir / "warmup_data_summary.md").write_text(markdown_summary(summary), encoding="utf-8")

    print(json.dumps({"ready_for_warmup": ready, "counts": derived_summary["counts_by_task_split"], "warnings": len(warnings_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
