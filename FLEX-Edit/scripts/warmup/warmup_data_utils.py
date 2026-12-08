#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Utilities for molecular warmup data preparation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    import pandas as pd
except Exception as exc:  # pragma: no cover
    pd = None
    PANDAS_IMPORT_ERROR = exc
else:
    PANDAS_IMPORT_ERROR = None

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception as exc:  # pragma: no cover
    Chem = None
    Descriptors = None
    QED = None
    MurckoScaffold = None
    RDKIT_IMPORT_ERROR = exc
else:
    RDKIT_IMPORT_ERROR = None


SMILES_KEYS = ["smiles", "SMILES", "canonical_smiles", "canonical_SMILES"]
TEXT_KEYS = ["text", "TEXT", "content", "abstract", "description", "definition"]
SMILES_EXTS = {".csv", ".jsonl", ".txt", ".smi"}
TEXT_EXTS = {".jsonl", ".txt", ".csv"}


def stable_hash(*parts: Any, n: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return h.hexdigest()[:n]


def stable_float(*parts: Any) -> float:
    value = int(stable_hash(*parts, n=16), 16)
    return value / float(16**16 - 1)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def qstats(values: list[int | float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    vals = sorted(float(v) for v in values)

    def q(p: float) -> float:
        idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return vals[idx]

    return {
        "n": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": q(0.50),
        "p90": q(0.90),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": vals[-1],
    }


def list_files(root: str | Path | None, exts: set[str]) -> list[Path]:
    if not root:
        return []
    base = Path(root)
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def norm_split(value: Any) -> str:
    s = str(value or "unknown").strip().lower()
    if s in {"val", "validation", "dev"}:
        return "valid"
    return s if s in {"train", "valid", "test"} else "unknown"


def infer_split_from_path(path: str | Path) -> str:
    parts = [p.lower() for p in Path(path).parts]
    if "train" in parts:
        return "train"
    if "valid" in parts or "val" in parts or "validation" in parts:
        return "valid"
    if "test" in parts:
        return "test"
    return "unknown"


def hash_split(key: str, seed: int = 42) -> str:
    r = stable_float(seed, key, "split")
    if r < 0.90:
        return "train"
    if r < 0.95:
        return "valid"
    return "test"


def csv_columns(path: Path) -> list[str]:
    if pd is not None:
        try:
            return list(pd.read_csv(path, nrows=0).columns)
        except Exception:
            return []
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return next(csv.reader(f))
    except Exception:
        return []


def count_csv_rows_estimate(path: Path) -> int | None:
    """Fast row-count estimate for very large warmup CSV files.

    The warmup SMILES CSV corpus is multi-GB. Counting lines in every file just
    to build a manifest adds a full extra pass before the real streaming work.
    We therefore use file size as a cheap estimate; exact split filtering is
    still enforced by the downstream reader.
    """
    try:
        size = path.stat().st_size
        return max(0, int(size / 64))
    except Exception:
        return None


def count_csv_set_splits(path: Path) -> dict[str, int]:
    if pd is None:
        return {}
    try:
        counts: Counter = Counter()
        for chunk in pd.read_csv(path, usecols=["set"], chunksize=200000):
            counts.update(norm_split(v) for v in chunk["set"].tolist())
        return dict(counts)
    except Exception:
        return {}


def find_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cols = list(columns)
    for cand in candidates:
        if cand in cols:
            return cand
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def token_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])


def load_smiles_tokenizer(tokenizer_dir: str) -> Any:
    from tokenizer.aggregated_tokenizer import SmilesAwareTokenizer

    return SmilesAwareTokenizer.from_pretrained(tokenizer_dir, use_fast=True)


def iter_smiles_rows(
    files: list[Path],
    *,
    csv_chunksize: int = 50000,
    allow_unknown_split_train: bool = False,
) -> Iterator[dict[str, Any]]:
    if pd is None:
        raise RuntimeError(f"pandas is required to read warmup CSV files: {PANDAS_IMPORT_ERROR}")
    for path in files:
        suffix = path.suffix.lower()
        path_split = infer_split_from_path(path)
        if suffix == ".csv":
            for chunk in pd.read_csv(path, chunksize=csv_chunksize):
                smiles_col = find_column(chunk.columns, SMILES_KEYS)
                if smiles_col is None:
                    yield {"_error": "missing_smiles_column", "source_file": str(path), "path_split": path_split}
                    continue
                has_set = "set" in chunk.columns
                for local_idx, row in chunk.iterrows():
                    raw_split = norm_split(row.get("set")) if has_set else path_split
                    if raw_split == "unknown" and allow_unknown_split_train:
                        split = "train"
                    else:
                        split = raw_split
                    smi = str(row.get(smiles_col, "")).strip()
                    if not smi or smi.lower() == "nan":
                        continue
                    yield {
                        "smiles": smi,
                        "split": split,
                        "raw_split": raw_split,
                        "source_file": str(path),
                        "row_index": int(local_idx),
                        "smiles_column": smiles_col,
                        "split_column": "set" if has_set else None,
                        "path_inferred_split": path_split,
                        "source": str(row.get("source", "")) if "source" in chunk.columns else "",
                    }
        elif suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for row_i, line in enumerate(f, start=1):
                    try:
                        obj = json.loads(line)
                    except Exception:
                        yield {"_error": "bad_json", "source_file": str(path), "row_index": row_i}
                        continue
                    smi = next((str(obj.get(k, "")).strip() for k in SMILES_KEYS if str(obj.get(k, "")).strip()), "")
                    if not smi:
                        continue
                    raw_split = norm_split(obj.get("set")) if "set" in obj else path_split
                    split = "train" if raw_split == "unknown" and allow_unknown_split_train else raw_split
                    yield {
                        "smiles": smi,
                        "split": split,
                        "raw_split": raw_split,
                        "source_file": str(path),
                        "row_index": row_i,
                        "smiles_column": None,
                        "split_column": "set" if "set" in obj else None,
                        "path_inferred_split": path_split,
                        "source": str(obj.get("source", "")),
                    }
        elif suffix in {".txt", ".smi"}:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for row_i, line in enumerate(f, start=1):
                    smi = line.strip().split()[0] if line.strip() else ""
                    if not smi:
                        continue
                    split = "train" if path_split == "unknown" and allow_unknown_split_train else path_split
                    yield {
                        "smiles": smi,
                        "split": split,
                        "raw_split": path_split,
                        "source_file": str(path),
                        "row_index": row_i,
                        "smiles_column": None,
                        "split_column": None,
                        "path_inferred_split": path_split,
                        "source": "",
                    }


def validate_complete_molecule(
    smiles: str,
    *,
    min_heavy_atoms: int = 1,
    max_heavy_atoms: int = 100,
    allow_multicomponent: bool = False,
    allow_dummy: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "raw_smiles": smiles,
        "valid": False,
        "failure_reason": None,
        "canonical_smiles": "",
        "mol": None,
        "heavy_atoms": None,
        "single_component": None,
    }
    if Chem is None:
        result["failure_reason"] = f"rdkit_unavailable: {RDKIT_IMPORT_ERROR}"
        return result
    raw = str(smiles or "").strip()
    if not raw:
        result["failure_reason"] = "empty_smiles"
        return result
    if "*" in raw and not allow_dummy:
        result["failure_reason"] = "contains_dummy"
        return result
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        result["failure_reason"] = "rdkit_parse_failed"
        return result
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if not canonical:
        result["failure_reason"] = "canonicalization_failed"
        return result
    if "*" in canonical and not allow_dummy:
        result["failure_reason"] = "contains_dummy"
        return result
    single_component = "." not in canonical
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    if not allow_multicomponent and not single_component:
        result["failure_reason"] = "multi_component"
        result.update({"canonical_smiles": canonical, "mol": mol, "heavy_atoms": heavy_atoms, "single_component": single_component})
        return result
    if heavy_atoms < min_heavy_atoms:
        result["failure_reason"] = "too_few_heavy_atoms"
        result.update({"canonical_smiles": canonical, "mol": mol, "heavy_atoms": heavy_atoms, "single_component": single_component})
        return result
    if heavy_atoms > max_heavy_atoms:
        result["failure_reason"] = "too_many_heavy_atoms"
        result.update({"canonical_smiles": canonical, "mol": mol, "heavy_atoms": heavy_atoms, "single_component": single_component})
        return result
    result.update(
        {
            "valid": True,
            "canonical_smiles": canonical,
            "mol": mol,
            "heavy_atoms": heavy_atoms,
            "single_component": single_component,
        }
    )
    return result


def compute_descriptors(mol: Any) -> dict[str, Any]:
    return {
        "logP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "QED": float(QED.qed(mol)),
        "HBA": int(Descriptors.NumHAcceptors(mol)),
        "HBD": int(Descriptors.NumHDonors(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "num_rings": int(Descriptors.RingCount(mol)),
        "num_rotatable_bonds": int(Descriptors.NumRotatableBonds(mol)),
    }


def descriptor_output(props: dict[str, Any]) -> str:
    return (
        f"logP={props['logP']:.3f}; TPSA={props['TPSA']:.3f}; QED={props['QED']:.3f}; "
        f"HBA={int(props['HBA'])}; HBD={int(props['HBD'])}; "
        f"HeavyAtoms={int(props['heavy_atoms'])}; Rings={int(props['num_rings'])}; "
        f"RotatableBonds={int(props['num_rotatable_bonds'])}"
    )


def randomized_smiles(mol: Any) -> str:
    return Chem.MolToSmiles(mol, canonical=False, doRandom=True, isomericSmiles=True)


def attachment_scaffold(mol: Any, *, max_dummy_atoms: int = 6) -> dict[str, Any]:
    out = {
        "ok": False,
        "failure_reason": None,
        "scaffold_smiles": "",
        "dummy_atom_count": 0,
    }
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        out["failure_reason"] = "murcko_failed"
        return out
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        out["failure_reason"] = "empty_murcko_scaffold"
        return out
    match = mol.GetSubstructMatch(scaffold)
    if not match:
        out["failure_reason"] = "murcko_not_substructure"
        return out
    mol_to_scaffold = {mol_idx: scaf_idx for scaf_idx, mol_idx in enumerate(match)}
    scaffold_atom_set = set(match)
    rw = Chem.RWMol(scaffold)
    dummy_count = 0
    # Add one dummy for each external substituent bond. This makes the scaffold
    # attachment-aware without treating it as a complete molecule.
    for mol_idx in match:
        scaf_idx = mol_to_scaffold[mol_idx]
        atom = mol.GetAtomWithIdx(mol_idx)
        for nbr in atom.GetNeighbors():
            nbr_idx = nbr.GetIdx()
            if nbr_idx in scaffold_atom_set:
                continue
            # MurckoScaffold strips external substituents. For attachment-aware
            # scaffolds, adding a dummy back onto an aromatic hetero atom must
            # also suppress the implicit H that RDKit may have introduced
            # during Murcko generation; otherwise n-substituted rings can become
            # [nH]* and fail to match the source molecule.
            scaf_atom = rw.GetAtomWithIdx(scaf_idx)
            scaf_atom.SetNoImplicit(True)
            scaf_atom.SetNumExplicitHs(0)
            dummy = Chem.Atom(0)
            dummy_idx = rw.AddAtom(dummy)
            rw.AddBond(scaf_idx, dummy_idx, Chem.BondType.SINGLE)
            dummy_count += 1
    if dummy_count <= 0:
        out["failure_reason"] = "no_attachment_dummy"
        return out
    if dummy_count > max_dummy_atoms:
        out["failure_reason"] = "too_many_dummy_atoms"
        out["dummy_atom_count"] = dummy_count
        return out
    try:
        scaf_mol = rw.GetMol()
        Chem.SanitizeMol(scaf_mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True, isomericSmiles=True)
    except Exception:
        try:
            scaf_smi = Chem.MolToSmiles(rw.GetMol(), canonical=True, isomericSmiles=True)
        except Exception:
            out["failure_reason"] = "scaffold_canonicalization_failed"
            return out
    if "*" not in scaf_smi:
        out["failure_reason"] = "scaffold_missing_dummy"
        return out
    try:
        query = Chem.MolFromSmarts(scaf_smi)
        if query is None:
            out["failure_reason"] = "scaffold_query_parse_failed"
            return out
        if not mol.HasSubstructMatch(query, useChirality=False):
            out["failure_reason"] = "scaffold_source_mismatch"
            return out
    except Exception:
        out["failure_reason"] = "scaffold_source_match_check_failed"
        return out
    out.update({"ok": True, "failure_reason": None, "scaffold_smiles": scaf_smi, "dummy_atom_count": dummy_count})
    return out


def classify_text_source(meta: dict[str, Any], path: Path) -> str:
    vals = [
        str(meta.get("source", "")),
        str(meta.get("subsource", "")),
        str(meta.get("bucket", "")),
        str(meta.get("dataset", "")),
        str(path),
    ]
    hay = " ".join(vals).lower()
    if "target" in hay and ("card" in hay or "e1" in hay or "e2" in hay or "e3" in hay or "e4" in hay or "e5" in hay):
        return "target_cards"
    if "target" in hay and ("rationale" in hay or "literature" in hay or "e6" in hay):
        return "target_rationale"
    if "chembl" in hay and "assay" in hay:
        return "chembl_assay"
    if "chembl" in hay and any(x in hay for x in ["property", "properties", "descriptor", "mol_grounded", "a_mol_grounded"]):
        return "chembl_properties"
    if "chebi" in hay or "wikidata" in hay:
        return "chebi_wikidata"
    if "pubmed" in hay or "document_abstract" in hay:
        return "pubmed_high_score"
    if "ord" in hay or "uspto" in hay:
        return "ord_uspto"
    return "other"


def iter_text_rows(path: Path, *, include_text_csv: bool, max_records: int | None = None) -> Iterator[dict[str, Any]]:
    if pd is None:
        raise RuntimeError(f"pandas is required to read text CSV files: {PANDAS_IMPORT_ERROR}")
    suffix = path.suffix.lower()
    count = 0
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                try:
                    obj = json.loads(line)
                except Exception:
                    yield {"_error": "bad_json", "source_file": str(path), "line_no": line_no}
                    continue
                text = next((str(obj.get(k, "")).strip() for k in TEXT_KEYS if str(obj.get(k, "")).strip()), "")
                if not text:
                    continue
                yield {
                    "text": text,
                    "split": norm_split(obj.get("split", obj.get("set", "unknown"))),
                    "source": str(obj.get("source", "")),
                    "bucket": str(obj.get("bucket", "")),
                    "meta": obj,
                    "source_file": str(path),
                    "line_no": line_no,
                }
                count += 1
                if max_records and count >= max_records:
                    return
    elif suffix == ".txt":
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line_no, line in enumerate(f, start=1):
                text = line.strip()
                if not text:
                    continue
                yield {"text": text, "split": "unknown", "source": "", "bucket": "", "meta": {}, "source_file": str(path), "line_no": line_no}
                count += 1
                if max_records and count >= max_records:
                    return
    elif suffix == ".csv":
        if not include_text_csv:
            yield {"_error": "csv_skipped_by_config", "source_file": str(path)}
            return
        columns = csv_columns(path)
        text_col = find_column(columns, TEXT_KEYS)
        if text_col is None:
            yield {"_error": "csv_missing_text_column", "source_file": str(path)}
            return
        for chunk in pd.read_csv(path, chunksize=20000):
            for local_idx, row in chunk.iterrows():
                text = str(row.get(text_col, "")).strip()
                if not text or text.lower() == "nan":
                    continue
                meta = {k: row.get(k) for k in chunk.columns if isinstance(k, str)}
                yield {
                    "text": text,
                    "split": norm_split(row.get("split", row.get("set", "unknown"))),
                    "source": str(row.get("source", "")),
                    "bucket": str(row.get("bucket", "")),
                    "meta": meta,
                    "source_file": str(path),
                    "line_no": int(local_idx),
                }
                count += 1
                if max_records and count >= max_records:
                    return


def safe_float(v: Any) -> float | None:
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except Exception:
        return None
