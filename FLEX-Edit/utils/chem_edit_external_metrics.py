# -*- coding: utf-8 -*-
"""Molecular editing metrics for FLEX-EditBench and the external benchmark."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, QED, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception as exc:  # pragma: no cover
    raise RuntimeError("RDKit is required for utils.chem_edit_external_metrics") from exc

from utils.chem_edit_parser import parse_generated_smiles
from utils.chemistry import canonical_smiles, normalize_prop_key, scaffold_matches_molecule

try:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:
    pass


LOOSE_THRESHOLDS = {"logP": 0.0, "QED": 0.0, "TPSA": 0.0, "HBA": 0.0, "HBD": 0.0}
STRICT_THRESHOLDS = {"logP": 0.5, "QED": 0.1, "TPSA": 10.0, "HBA": 1.0, "HBD": 1.0}


def external_threshold_success(delta: float, threshold: float) -> bool:
    """MoleculeSTM-style hit: positive thresholds require delta strictly over threshold."""
    return float(delta) > 0.0 if float(threshold) <= 0.0 else float(delta) > float(threshold)


def compute_properties(smiles: str | None) -> dict[str, float] | None:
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


def molecule_similarity(smiles_a: str | None, smiles_b: str | None) -> float | None:
    mol_a = Chem.MolFromSmiles(smiles_a or "")
    mol_b = Chem.MolFromSmiles(smiles_b or "")
    if mol_a is None or mol_b is None:
        return None
    fp_a = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_a, 2, nBits=2048)
    fp_b = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_b, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def murcko_scaffold_smiles(smiles: str | None) -> str | None:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return None


def signed_delta(source_props: dict[str, Any], candidate_props: dict[str, Any], objective: dict[str, Any]) -> float | None:
    prop = normalize_prop_key(objective.get("prop_key", ""))
    direction = str(objective.get("direction", "")).lower()
    if prop not in source_props or prop not in candidate_props:
        return None
    try:
        src = float(source_props[prop])
        cand = float(candidate_props[prop])
    except Exception:
        return None
    if direction == "increase":
        return cand - src
    if direction == "decrease":
        return src - cand
    return None


def objective_key(idx: int, objective: dict[str, Any]) -> str:
    prop = normalize_prop_key(objective.get("prop_key", ""))
    direction = str(objective.get("direction", "")).lower()
    threshold = objective.get("threshold", objective.get("effective_threshold", ""))
    return f"{idx}:{prop}:{direction}:{threshold}"


def objective_hits(
    source_props: dict[str, Any],
    candidate_props: dict[str, Any],
    objectives: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    signed_deltas: dict[str, float | None] = {}
    success_flags: dict[str, bool] = {}
    wrong_direction_flags: dict[str, bool] = {}
    insufficient_flags: dict[str, bool] = {}
    for idx, objective in enumerate(objectives or []):
        prop = normalize_prop_key(objective.get("prop_key", ""))
        key = objective_key(idx, objective)
        delta = signed_delta(source_props, candidate_props, objective)
        signed_deltas[key] = delta
        if delta is None or (isinstance(delta, float) and math.isnan(delta)):
            success_flags[key] = False
            wrong_direction_flags[key] = False
            insufficient_flags[key] = False
            continue
        threshold = float(thresholds.get(prop, 0.0))
        success = external_threshold_success(float(delta), threshold)
        success_flags[key] = bool(success)
        wrong_direction_flags[key] = bool(float(delta) < 0.0)
        insufficient_flags[key] = bool(float(delta) >= 0.0 and not success)
    return {
        "signed_deltas": signed_deltas,
        "success_flags": success_flags,
        "wrong_direction_flags": wrong_direction_flags,
        "insufficient_flags": insufficient_flags,
        "all_success": bool(success_flags) and all(success_flags.values()),
        "any_wrong_direction": any(wrong_direction_flags.values()),
        "any_insufficient_magnitude": any(insufficient_flags.values()),
    }


def source_smiles_from_record(row: dict[str, Any]) -> str:
    source = row.get("source") or {}
    if isinstance(source, dict):
        return source.get("canonical_smiles") or source.get("smiles") or ""
    return str(source or "")


def source_props_from_record(row: dict[str, Any], source_canonical: str | None = None) -> dict[str, Any]:
    source = row.get("source") or {}
    props: dict[str, Any] = {}
    if isinstance(source, dict):
        props.update(source.get("props") or {})
    computed = compute_properties(source_canonical) if source_canonical else None
    if computed:
        computed.update(props)
        props = computed
    return props


def scaffold_from_record(row: dict[str, Any]) -> str:
    scaffold = row.get("scaffold")
    if isinstance(scaffold, dict):
        return scaffold.get("canonical") or scaffold.get("smiles") or ""
    return scaffold or (row.get("scaffold_meta") or {}).get("canonical") or ""


def scaffold_to_smiles(scaffold: Any, scaffold_meta: dict[str, Any] | None = None) -> str:
    """Normalize scaffold payloads from benchmark records to a SMILES string."""
    if isinstance(scaffold, dict):
        return str(scaffold.get("canonical") or scaffold.get("smiles") or scaffold.get("raw") or "")
    if scaffold:
        return str(scaffold)
    meta = scaffold_meta or {}
    if isinstance(meta, dict):
        return str(meta.get("canonical") or meta.get("smiles") or meta.get("raw") or "")
    return ""


def scaffold_policy_from_constraint(
    constraint_mode: str | None = None,
    scaffold_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mode = str(constraint_mode or "").strip()
    meta = scaffold_meta or {}
    scaffold_type = str(meta.get("scaffold_type") or "").strip() if isinstance(meta, dict) else ""
    if mode == "no_scaffold" or scaffold_type == "not_provided":
        return {
            "constraint_mode": mode or "no_scaffold",
            "scaffold_type": scaffold_type or "not_provided",
            "scaffold_required": False,
            "scaffold_preferred": False,
        }
    if mode == "flexible_scaffold" or scaffold_type == "murcko_no_attachment_preferred":
        return {
            "constraint_mode": mode or "flexible_scaffold",
            "scaffold_type": scaffold_type or "murcko_no_attachment_preferred",
            "scaffold_required": False,
            "scaffold_preferred": True,
        }
    return {
        "constraint_mode": mode or "hard_scaffold",
        "scaffold_type": scaffold_type or "attachment_required",
        "scaffold_required": True,
        "scaffold_preferred": True,
    }


def objectives_from_record(row: dict[str, Any]) -> list[dict[str, Any]]:
    return row.get("reward_objectives") or row.get("objectives") or []


def candidate_from_record(row: dict[str, Any]) -> str | None:
    if row.get("candidate_smiles"):
        return str(row.get("candidate_smiles"))
    if row.get("candidate_canonical"):
        return str(row.get("candidate_canonical"))
    text = raw_generated_text(row)
    cand, _ = parse_generated_smiles(text)
    return cand


def raw_generated_text(row: dict[str, Any]) -> str:
    parse_info = row.get("parse_info") or {}
    return str(parse_info.get("raw_text") or row.get("raw_generated_text") or row.get("generated_text") or "")


def namespaced_token_leak(generated_text: str | None) -> bool:
    text = generated_text or ""
    if "<smi:" not in text:
        return False
    spans = re.findall(r"<SMILES>\s*(.*?)\s*</SMILES>", text, flags=re.DOTALL)
    if spans:
        return any("<smi:" in span for span in spans)
    return "<smi:" in text


def repetition_loop(generated_text: str | None, candidate_smiles: str | None = None) -> bool:
    text = generated_text or ""
    cand = candidate_smiles or ""
    if "</SMILES>" in text:
        tail = text.split("</SMILES>", 1)[1].replace("<|endoftext|>", "").strip()
        if not tail:
            text = cand
    if re.search(r"<smi:C>(?:\s*<smi:C>){30,}", text):
        return True
    if re.search(r"(?<![a-zA-Z])C{31,}(?![a-zA-Z])", cand):
        return True
    for width, reps in [(2, 18), (3, 14)]:
        if re.search(rf"(.{{{width}}})\1{{{reps},}}", cand):
            return True
    return False


def objective_signature(row: dict[str, Any]) -> str:
    if row.get("objective_signature"):
        return str(row["objective_signature"])
    parts = []
    for objective in objectives_from_record(row):
        prop = normalize_prop_key(objective.get("prop_key", ""))
        direction = str(objective.get("direction", "")).lower()
        threshold = objective.get("threshold", objective.get("effective_threshold", ""))
        parts.append(f"{prop}:{direction}:{threshold}")
    return "|".join(parts) if parts else "unknown"


def task_id(row: dict[str, Any]) -> str:
    for key in ["task_id", "task", "case_type", "difficulty"]:
        if row.get(key):
            return str(row[key])
    for container in [row.get("meta"), row.get("provenance")]:
        if isinstance(container, dict):
            for key in ["task_id", "task", "case_type", "dataset"]:
                if container.get(key):
                    return str(container[key])
    return "unknown"


def compute_candidate_metrics(
    *,
    source_smiles: str,
    candidate_smiles: str | None,
    scaffold: str,
    objectives: list[dict[str, Any]],
    source_props: dict[str, Any] | None = None,
    candidate_props: dict[str, Any] | None = None,
    parse_info: dict[str, Any] | None = None,
    generated_text: str | None = None,
    benchmark_flags: dict[str, Any] | None = None,
    constraint_mode: str | None = None,
    scaffold_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_canon = canonical_smiles(source_smiles)
    candidate_canon = canonical_smiles(candidate_smiles) if candidate_smiles else None
    src_props = compute_properties(source_canon) if source_canon else {}
    src_props.update(source_props or {})
    cand_props = candidate_props or (compute_properties(candidate_canon) if candidate_canon else None) or {}
    format_valid = bool((parse_info or {}).get("format_valid", bool(candidate_smiles)))
    rdkit_valid = bool(candidate_canon and cand_props)
    single_component = bool(candidate_canon and "." not in candidate_canon)
    scaffold_smiles = scaffold_to_smiles(scaffold, scaffold_meta)
    attachment_match = bool(scaffold_smiles and candidate_canon and scaffold_matches_molecule(scaffold_smiles, candidate_canon))
    source_murcko = murcko_scaffold_smiles(source_canon)
    candidate_murcko = murcko_scaffold_smiles(candidate_canon)
    murcko_match = bool(source_murcko is not None and candidate_murcko is not None and source_murcko == candidate_murcko)
    loose = objective_hits(src_props, cand_props, objectives, LOOSE_THRESHOLDS)
    strict = objective_hits(src_props, cand_props, objectives, STRICT_THRESHOLDS)
    prompt = {"thresholds": {}}
    prompt_thresholds = {}
    for idx, objective in enumerate(objectives or []):
        prop = normalize_prop_key(objective.get("prop_key", ""))
        threshold = float(objective.get("threshold", objective.get("effective_threshold", STRICT_THRESHOLDS.get(prop, 0.0))) or 0.0)
        prompt_thresholds[objective_key(idx, objective)] = threshold
    prompt["thresholds"] = prompt_thresholds
    prompt_hit = objective_hits(src_props, cand_props, objectives, {normalize_prop_key(o.get("prop_key", "")): float(o.get("threshold", o.get("effective_threshold", 0.0)) or 0.0) for o in objectives or []})
    copy_source = bool(source_canon and candidate_canon and source_canon == candidate_canon)
    similarity = molecule_similarity(source_canon, candidate_canon) if source_canon and candidate_canon else None
    heavy_delta = None
    if src_props.get("heavy_atoms") is not None and cand_props.get("heavy_atoms") is not None:
        heavy_delta = float(cand_props["heavy_atoms"]) - float(src_props["heavy_atoms"])
    charge_delta = None
    if src_props.get("formal_charge") is not None and cand_props.get("formal_charge") is not None:
        charge_delta = float(cand_props["formal_charge"]) - float(src_props["formal_charge"])
    formal_charge = cand_props.get("formal_charge")
    low_similarity = similarity is not None and similarity < 0.25
    large_heavy_delta = heavy_delta is not None and abs(float(heavy_delta)) > 12.0
    large_charge_delta = charge_delta is not None and abs(float(charge_delta)) > 1.0
    extreme_charge = formal_charge is not None and abs(float(formal_charge)) > 2.0
    leak = namespaced_token_leak(generated_text)
    repetition = repetition_loop(generated_text, candidate_smiles)
    property_hack = bool(low_similarity or large_heavy_delta or large_charge_delta or extreme_charge)
    scaffold_policy = scaffold_policy_from_constraint(constraint_mode, scaffold_meta)
    scaffold_satisfied = bool(attachment_match) if scaffold_policy["scaffold_required"] else True
    murcko_comparable = bool(source_murcko is not None and candidate_murcko is not None)
    murcko_changed = bool(murcko_comparable and not murcko_match)
    property_success = bool(
        format_valid
        and rdkit_valid
        and single_component
        and prompt_hit["all_success"]
        and not copy_source
        and not property_hack
    )
    complete = bool(
        format_valid
        and rdkit_valid
        and single_component
        and scaffold_satisfied
        and prompt_hit["all_success"]
        and not copy_source
        and not property_hack
    )
    mode = str(scaffold_policy["constraint_mode"])
    hard_complete_success = bool(mode == "hard_scaffold" and complete)
    flex_property_success = bool(mode == "flexible_scaffold" and property_success)
    flex_retained_success = bool(flex_property_success and murcko_match)
    flex_relaxed_success = bool(flex_property_success and murcko_changed)
    failed_relaxation = bool(mode == "flexible_scaffold" and murcko_changed and not flex_property_success)
    no_scaffold_property_success = bool(mode == "no_scaffold" and property_success)
    return {
        "source_canonical": source_canon,
        "candidate_canonical": candidate_canon,
        "source_props": src_props,
        "candidate_props": cand_props,
        "format_valid": format_valid,
        "rdkit_valid": rdkit_valid,
        "single_component": single_component,
        "multi_component": bool(candidate_canon and "." in candidate_canon),
        "same_scaffold_murcko": murcko_match,
        "same_scaffold_attachment": attachment_match,
        "murcko_scaffold_comparable": murcko_comparable,
        "murcko_scaffold_changed": murcko_changed,
        "constraint_mode": scaffold_policy["constraint_mode"],
        "scaffold_type": scaffold_policy["scaffold_type"],
        "scaffold_required": bool(scaffold_policy["scaffold_required"]),
        "scaffold_preferred": bool(scaffold_policy["scaffold_preferred"]),
        "scaffold_satisfied": scaffold_satisfied,
        "source_murcko": source_murcko,
        "candidate_murcko": candidate_murcko,
        "hit_loose": bool(loose["all_success"]),
        "hit_strict": bool(strict["all_success"]),
        "all_objectives_success": bool(prompt_hit["all_success"]),
        "wrong_direction": bool(prompt_hit["any_wrong_direction"] or loose["any_wrong_direction"] or strict["any_wrong_direction"]),
        "insufficient_magnitude": bool(prompt_hit["any_insufficient_magnitude"] or strict["any_insufficient_magnitude"]),
        "copy_source": copy_source,
        "complete_edit_success": complete,
        "mode_property_success": property_success,
        "hard_complete_success": hard_complete_success,
        "flex_property_success": flex_property_success,
        "flex_retained_success": flex_retained_success,
        "flex_relaxed_success": flex_relaxed_success,
        "failed_relaxation": failed_relaxation,
        "unnecessary_scaffold_change": None,
        "no_scaffold_property_success": no_scaffold_property_success,
        "property_hack": property_hack,
        "low_similarity_lt_0.25": bool(low_similarity),
        "large_heavy_delta": bool(large_heavy_delta),
        "large_charge_delta": bool(large_charge_delta),
        "extreme_charge": bool(extreme_charge),
        "source_similarity": similarity,
        "heavy_atom_delta": heavy_delta,
        "formal_charge_delta": charge_delta,
        "formal_charge": formal_charge,
        "namespaced_token_leak": leak,
        "repetition_loop": repetition,
        "num_objectives": len(objectives or []),
        "loose_eval": loose,
        "strict_eval": strict,
        "prompt_eval": prompt_hit,
        "benchmark_flags": benchmark_flags or {},
    }


def enrich_prediction_record(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    cand = candidate_from_record(out)
    source_canon = canonical_smiles(source_smiles_from_record(out))
    scaffold_meta = dict(out.get("scaffold_meta") or {})
    if out.get("scaffold_type") and not scaffold_meta.get("scaffold_type"):
        scaffold_meta["scaffold_type"] = out.get("scaffold_type")
    metrics = compute_candidate_metrics(
        source_smiles=source_canon or source_smiles_from_record(out),
        candidate_smiles=cand,
        scaffold=scaffold_from_record(out),
        objectives=objectives_from_record(out),
        source_props=source_props_from_record(out, source_canon),
        candidate_props=out.get("candidate_props"),
        parse_info=out.get("parse_info") or {},
        generated_text=raw_generated_text(out),
        benchmark_flags=out.get("benchmark_flags") or {},
        constraint_mode=out.get("constraint_mode"),
        scaffold_meta=scaffold_meta,
    )
    out["external_metrics"] = metrics
    out["_task_id"] = task_id(out)
    out["_objective_signature"] = objective_signature(out)
    out["_constraint_mode"] = metrics.get("constraint_mode") or "unknown"
    return out


def prompt_group_key(row: dict[str, Any], line_idx: int) -> str:
    if row.get("eval_index") is not None:
        return f"eval:{row['eval_index']}"
    if row.get("case_row_id") is not None:
        return f"case:{row['case_row_id']}"
    if row.get("prompt_id") is not None:
        return f"prompt_id:{row['prompt_id']}"
    if row.get("prompt") is not None:
        return f"prompt:{hash(row['prompt'])}"
    return f"line:{line_idx}"


def sequence_index(row: dict[str, Any], line_idx: int) -> int:
    try:
        return int(row.get("sequence_index"))
    except Exception:
        return line_idx


def group_prediction_records(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        key = str(row.get("constraint_mode") or ""), prompt_group_key(row, idx)
        grouped[key].append((sequence_index(row, idx), idx, row))
    groups = []
    for entries in grouped.values():
        entries.sort(key=lambda x: (x[0], x[1]))
        groups.append([row for _, _, row in entries])
    groups.sort(key=lambda g: min(int(r.get("eval_index", 10**12)) if r.get("eval_index") is not None else 10**12 for r in g))
    return groups


def _rate(values: list[bool], denom: int) -> float | None:
    return sum(bool(v) for v in values) / denom if denom else None


def _none_aware_rate(values: list[Any]) -> float | None:
    vals = [bool(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _mode_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    hard = [m for m in metrics if m.get("constraint_mode") == "hard_scaffold"]
    flex = [m for m in metrics if m.get("constraint_mode") == "flexible_scaffold"]
    no_scaf = [m for m in metrics if m.get("constraint_mode") == "no_scaffold"]
    flex_success = [m for m in flex if m.get("flex_property_success")]
    no_success = [m for m in no_scaf if m.get("no_scaffold_property_success")]
    hard_n = len(hard)
    flex_n = len(flex)
    no_n = len(no_scaf)
    return {
        "hard_scaffold": {
            "count_prompts": hard_n,
            "valid_ratio": _rate([m["rdkit_valid"] for m in hard], hard_n),
            "hit_ratio_loose": _rate([m["hit_loose"] for m in hard], hard_n),
            "hit_ratio_strict": _rate([m["hit_strict"] for m in hard], hard_n),
            "attachment_scaffold_match_rate": _rate([m["same_scaffold_attachment"] for m in hard], hard_n),
            "hard_complete_success_rate": _rate([m["hard_complete_success"] for m in hard], hard_n),
            "copy_source_rate": _rate([m["copy_source"] for m in hard], hard_n),
            "wrong_direction_rate": _rate([m["wrong_direction"] for m in hard], hard_n),
            "property_hack_rate": _rate([m["property_hack"] for m in hard], hard_n),
            "source_similarity_mean": _mean([m.get("source_similarity") for m in hard]),
            "heavy_atom_delta_mean": _mean([m.get("heavy_atom_delta") for m in hard]),
        },
        "flexible_scaffold": {
            "count_prompts": flex_n,
            "valid_ratio": _rate([m["rdkit_valid"] for m in flex], flex_n),
            "hit_ratio_loose": _rate([m["hit_loose"] for m in flex], flex_n),
            "hit_ratio_strict": _rate([m["hit_strict"] for m in flex], flex_n),
            "flex_property_success_rate": _rate([m["flex_property_success"] for m in flex], flex_n),
            "flex_scaffold_retained_murcko_ratio": _rate([m["same_scaffold_murcko"] for m in flex], flex_n),
            "flex_scaffold_changed_murcko_ratio": _rate([m["murcko_scaffold_changed"] for m in flex], flex_n),
            "flex_retained_success_rate": _rate([m["flex_retained_success"] for m in flex], flex_n),
            "flex_relaxed_success_rate": _rate([m["flex_relaxed_success"] for m in flex], flex_n),
            "retained_ratio_among_flex_success": _rate([m["same_scaffold_murcko"] for m in flex_success], len(flex_success)),
            "changed_ratio_among_flex_success": _rate([m["murcko_scaffold_changed"] for m in flex_success], len(flex_success)),
            "failed_relaxation_rate": _rate([m["failed_relaxation"] for m in flex], flex_n),
            "unnecessary_scaffold_change_rate": _none_aware_rate([m.get("unnecessary_scaffold_change") for m in flex]),
            "copy_source_rate": _rate([m["copy_source"] for m in flex], flex_n),
            "wrong_direction_rate": _rate([m["wrong_direction"] for m in flex], flex_n),
            "property_hack_rate": _rate([m["property_hack"] for m in flex], flex_n),
            "source_similarity_mean": _mean([m.get("source_similarity") for m in flex]),
            "heavy_atom_delta_mean": _mean([m.get("heavy_atom_delta") for m in flex]),
        },
        "no_scaffold": {
            "count_prompts": no_n,
            "valid_ratio": _rate([m["rdkit_valid"] for m in no_scaf], no_n),
            "hit_ratio_loose": _rate([m["hit_loose"] for m in no_scaf], no_n),
            "hit_ratio_strict": _rate([m["hit_strict"] for m in no_scaf], no_n),
            "no_scaffold_property_success_rate": _rate([m["no_scaffold_property_success"] for m in no_scaf], no_n),
            "copy_source_rate": _rate([m["copy_source"] for m in no_scaf], no_n),
            "wrong_direction_rate": _rate([m["wrong_direction"] for m in no_scaf], no_n),
            "property_hack_rate": _rate([m["property_hack"] for m in no_scaf], no_n),
            "large_edit_rate": _rate([m["large_heavy_delta"] for m in no_scaf], no_n),
            "source_similarity_mean": _mean([m.get("source_similarity") for m in no_scaf]),
            "heavy_atom_delta_mean": _mean([m.get("heavy_atom_delta") for m in no_scaf]),
            "retained_murcko_ratio_for_diagnostics": _rate([m["same_scaffold_murcko"] for m in no_scaf], no_n),
            "changed_murcko_ratio_for_diagnostics": _rate([m["murcko_scaffold_changed"] for m in no_scaf], no_n),
            "retained_ratio_among_no_scaffold_success": _rate([m["same_scaffold_murcko"] for m in no_success], len(no_success)),
            "changed_ratio_among_no_scaffold_success": _rate([m["murcko_scaffold_changed"] for m in no_success], len(no_success)),
        },
    }


def summarize_enriched_groups(groups: list[list[dict[str, Any]]]) -> dict[str, Any]:
    top1 = [group[0] for group in groups if group]
    n = len(top1)
    metrics = [r["external_metrics"] for r in top1]
    single = [m for m in metrics if int(m.get("num_objectives") or 0) == 1]
    multi = [m for m in metrics if int(m.get("num_objectives") or 0) > 1]
    has_topk = any(len(group) > 1 for group in groups)
    topk_hit_loose = [any(bool(r["external_metrics"]["hit_loose"]) for r in group) for group in groups] if has_topk else None
    topk_hit_strict = [any(bool(r["external_metrics"]["hit_strict"]) for r in group) for group in groups] if has_topk else None
    topk_complete = [any(bool(r["external_metrics"]["complete_edit_success"]) for r in group) for group in groups] if has_topk else None
    charge_dist = Counter(str(m.get("formal_charge_delta")) for m in metrics if m.get("formal_charge_delta") is not None)
    external = {
        "valid_ratio": _rate([m["rdkit_valid"] for m in metrics], n),
        "same_scaffold_ratio_murcko": _rate([m["same_scaffold_murcko"] for m in metrics], n),
        "same_scaffold_ratio_attachment": _rate([m["same_scaffold_attachment"] for m in metrics], n),
        "hit_ratio_loose": _rate([m["hit_loose"] for m in metrics], n),
        "hit_ratio_strict": _rate([m["hit_strict"] for m in metrics], n),
        "single_objective_hit_loose": _rate([m["hit_loose"] for m in single], len(single)),
        "single_objective_hit_strict": _rate([m["hit_strict"] for m in single], len(single)),
        "multi_objective_hit_loose": _rate([m["hit_loose"] for m in multi], len(multi)),
        "multi_objective_hit_strict": _rate([m["hit_strict"] for m in multi], len(multi)),
        "top_k_hit_loose": _rate(topk_hit_loose, n) if topk_hit_loose is not None else None,
        "top_k_hit_strict": _rate(topk_hit_strict, n) if topk_hit_strict is not None else None,
    }
    diagnostic = {
        "format_valid_rate": _rate([m["format_valid"] for m in metrics], n),
        "RDKit_valid_rate": _rate([m["rdkit_valid"] for m in metrics], n),
        "single_component_rate": _rate([m["single_component"] for m in metrics], n),
        "attachment_scaffold_match_rate": _rate([m["same_scaffold_attachment"] for m in metrics], n),
        "complete_edit_success_rate": _rate([m["complete_edit_success"] for m in metrics], n),
        "copy_source_rate": _rate([m["copy_source"] for m in metrics], n),
        "wrong_direction_rate": _rate([m["wrong_direction"] for m in metrics], n),
        "property_hack_rate": _rate([m["property_hack"] for m in metrics], n),
        "source_similarity_mean": _mean([m.get("source_similarity") for m in metrics]),
        "heavy_atom_delta_mean": _mean([m.get("heavy_atom_delta") for m in metrics]),
        "formal_charge_delta_distribution": dict(charge_dist.most_common()),
        "namespaced_token_leak_rate": _rate([m["namespaced_token_leak"] for m in metrics], n),
        "repetition_loop_rate": _rate([m["repetition_loop"] for m in metrics], n),
        "low_similarity_rate": _rate([m["low_similarity_lt_0.25"] for m in metrics], n),
        "large_heavy_delta_rate": _rate([m["large_heavy_delta"] for m in metrics], n),
        "large_charge_delta_rate": _rate([m["large_charge_delta"] for m in metrics], n),
        "extreme_charge_rate": _rate([m["extreme_charge"] for m in metrics], n),
        "top_k_complete_edit_success_rate": _rate(topk_complete, n) if topk_complete is not None else None,
    }
    return {
        "count_prompts": n,
        "count_candidates": sum(len(group) for group in groups),
        "num_single_objective_prompts": len(single),
        "num_multi_objective_prompts": len(multi),
        "has_multiple_candidates": has_topk,
        "external_comparable_metrics": external,
        "diagnostic_metrics": diagnostic,
        "mode_specific_metrics": _mode_metrics(metrics),
    }


def summarize_by_key(groups: list[list[dict[str, Any]]], key: str) -> dict[str, Any]:
    buckets: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for group in groups:
        if group:
            buckets[str(group[0].get(key) or "unknown")].append(group)
    return {name: summarize_enriched_groups(bucket) for name, bucket in sorted(buckets.items())}


def summarize_by_two_keys(groups: list[list[dict[str, Any]]], key_a: str, key_b: str) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[list[dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
    for group in groups:
        if not group:
            continue
        first = group[0]
        a = str(first.get(key_a) or "unknown")
        b = str(first.get(key_b) or "unknown")
        buckets[a][b].append(group)
    return {
        a: {b: summarize_enriched_groups(bucket) for b, bucket in sorted(inner.items())}
        for a, inner in sorted(buckets.items())
    }


def metrics_markdown(metrics: dict[str, Any], title: str = "FLEX-Edit metrics") -> str:
    lines = [f"# {title}", "", "## Counts", ""]
    for key in ["count_prompts", "count_candidates", "num_single_objective_prompts", "num_multi_objective_prompts", "has_multiple_candidates"]:
        lines.append(f"- `{key}`: {metrics.get(key)}")
    lines.extend(["", "## External-Compatible", ""])
    for key, value in metrics.get("external_comparable_metrics", {}).items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Diagnostic", ""])
    for key, value in metrics.get("diagnostic_metrics", {}).items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Mode-Specific", ""])
    for mode, mode_metrics in metrics.get("mode_specific_metrics", {}).items():
        lines.append(f"### {mode}")
        for key, value in mode_metrics.items():
            lines.append(f"- `{key}`: {value}")
        lines.append("")
    return "\n".join(lines) + "\n"


def metrics_by_constraint_mode_markdown(by_mode: dict[str, Any], title: str = "Metrics by Constraint Mode") -> str:
    lines = [f"# {title}", ""]
    for mode, metrics in sorted(by_mode.items()):
        lines.append(f"## {mode}")
        lines.append("")
        lines.append(f"- `count_prompts`: {metrics.get('count_prompts')}")
        external = metrics.get("external_comparable_metrics", {})
        diagnostic = metrics.get("diagnostic_metrics", {})
        mode_specific = (metrics.get("mode_specific_metrics") or {}).get(mode, {})
        for key in [
            "valid_ratio",
            "hit_ratio_loose",
            "hit_ratio_strict",
            "same_scaffold_ratio_murcko",
            "same_scaffold_ratio_attachment",
        ]:
            lines.append(f"- `{key}`: {external.get(key)}")
        for key in ["complete_edit_success_rate", "copy_source_rate", "wrong_direction_rate", "property_hack_rate"]:
            lines.append(f"- `{key}`: {diagnostic.get(key)}")
        for key, value in mode_specific.items():
            if key == "count_prompts":
                continue
            lines.append(f"- `{key}`: {value}")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_metrics_bundle(out_dir: str | Path, metrics: dict[str, Any], groups: list[list[dict[str, Any]]] | None = None, title: str = "FLEX-Edit metrics") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_external.json").write_text(json.dumps({"external_comparable_metrics": metrics.get("external_comparable_metrics", {})}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "metrics_external.md").write_text(metrics_markdown(metrics, title), encoding="utf-8")
    (out / "metrics_diagnostic.json").write_text(json.dumps({"diagnostic_metrics": metrics.get("diagnostic_metrics", {})}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "metrics_diagnostic.md").write_text(metrics_markdown(metrics, title + " Diagnostics"), encoding="utf-8")
    (out / "metrics_mode_specific.json").write_text(json.dumps({"mode_specific_metrics": metrics.get("mode_specific_metrics", {})}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if groups is not None:
        by_task = summarize_by_key(groups, "_task_id")
        by_sig = summarize_by_key(groups, "_objective_signature")
        by_mode = summarize_by_key(groups, "_constraint_mode")
        by_mode_task = summarize_by_two_keys(groups, "_constraint_mode", "_task_id")
        by_mode_sig = summarize_by_two_keys(groups, "_constraint_mode", "_objective_signature")
        (out / "metrics_by_task_id.json").write_text(json.dumps(by_task, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "metrics_by_objective_signature.json").write_text(json.dumps(by_sig, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "metrics_by_constraint_mode.json").write_text(json.dumps(by_mode, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "metrics_by_constraint_mode.md").write_text(metrics_by_constraint_mode_markdown(by_mode, title + " by Constraint Mode"), encoding="utf-8")
        (out / "metrics_by_constraint_mode_and_task_id.json").write_text(json.dumps(by_mode_task, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "metrics_by_constraint_mode_and_objective_signature.json").write_text(json.dumps(by_mode_sig, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
