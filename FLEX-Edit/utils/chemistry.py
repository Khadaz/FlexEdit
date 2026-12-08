# -*- coding: utf-8 -*-
"""RDKit helpers shared by FLEX-Edit scoring and generation."""

from __future__ import annotations

import re
from typing import Any

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, QED, rdMolDescriptors
except Exception as exc:  # pragma: no cover
    raise RuntimeError("RDKit is required for utils.chemistry") from exc


PROP_KEYS = ["logP", "TPSA", "QED", "HBA", "HBD"]
DEFAULT_PROP_SCALES = {"logP": 1.0, "TPSA": 20.0, "QED": 0.2, "HBA": 1.0, "HBD": 1.0}


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _query_from_scaffold(scaffold: str):
    if not scaffold:
        return None
    raw = re.sub(r"\[\*:\d+\]", "*", scaffold)
    q = Chem.MolFromSmarts(raw)
    if q is not None:
        return q
    mol = Chem.MolFromSmiles(scaffold)
    if mol is not None:
        return mol
    return Chem.MolFromSmarts(scaffold)


def scaffold_matches_molecule(scaffold: str, molecule_smiles: str) -> bool:
    query = _query_from_scaffold(scaffold)
    mol = Chem.MolFromSmiles(molecule_smiles or "")
    if query is None or mol is None:
        return False
    try:
        return bool(mol.HasSubstructMatch(query, useChirality=False))
    except Exception:
        return False


def compute_properties(smiles: str) -> dict[str, float] | None:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return None
    return {
        "logP": float(Descriptors.MolLogP(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "QED": float(QED.qed(mol)),
        "HBA": float(Descriptors.NumHAcceptors(mol)),
        "HBD": float(Descriptors.NumHDonors(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "formal_charge": float(sum(a.GetFormalCharge() for a in mol.GetAtoms())),
        "num_rings": float(Descriptors.RingCount(mol)),
    }


def molecule_similarity(smiles_a: str, smiles_b: str) -> float | None:
    mol_a = Chem.MolFromSmiles(smiles_a or "")
    mol_b = Chem.MolFromSmiles(smiles_b or "")
    if mol_a is None or mol_b is None:
        return None
    fp_a = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_a, 2, nBits=2048)
    fp_b = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_b, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def normalize_prop_key(prop_key: str) -> str:
    m = {"logp": "logP", "tpsa": "TPSA", "qed": "QED", "hba": "HBA", "hbd": "HBD"}
    return m.get(str(prop_key).strip().lower(), str(prop_key).strip())


def objective_key(obj: dict[str, Any]) -> str:
    prop = normalize_prop_key(obj.get("prop_key", ""))
    direction = str(obj.get("direction", "")).lower()
    threshold = float(obj.get("threshold", 0.0) or 0.0)
    return f"{prop}:{direction}:{threshold:g}"


def objective_success(
    source_props: dict[str, Any],
    candidate_props: dict[str, Any],
    objectives: list[dict[str, Any]],
) -> dict[str, Any]:
    signed_deltas: dict[str, float] = {}
    success_flags: dict[str, bool] = {}
    wrong_direction_flags: dict[str, bool] = {}
    for obj in objectives or []:
        prop = normalize_prop_key(obj.get("prop_key", ""))
        direction = str(obj.get("direction", "")).lower()
        threshold = float(obj.get("threshold", 0.0) or 0.0)
        if prop not in source_props or prop not in candidate_props:
            key = objective_key(obj)
            signed_deltas[key] = float("nan")
            success_flags[key] = False
            wrong_direction_flags[key] = False
            continue
        src = float(source_props[prop])
        cand = float(candidate_props[prop])
        signed = cand - src if direction == "increase" else src - cand
        key = objective_key(obj)
        signed_deltas[key] = float(signed)
        success = signed > 0 if threshold <= 0 else signed > threshold
        success_flags[key] = bool(success)
        wrong_direction_flags[key] = bool(signed < 0)
    return {
        "signed_deltas": signed_deltas,
        "success_flags": success_flags,
        "wrong_direction_flags": wrong_direction_flags,
        "all_objectives_success": bool(success_flags) and all(success_flags.values()),
        "any_wrong_direction": any(wrong_direction_flags.values()),
    }

