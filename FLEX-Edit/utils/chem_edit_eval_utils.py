# -*- coding: utf-8 -*-
"""Aggregation helpers for molecular edit evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def bucket_dummy_count(x: Any) -> str:
    try:
        n = int(x)
    except Exception:
        return "unknown"
    if n <= 0:
        return "0"
    if n <= 6:
        return str(n)
    return ">6"


def scaffold_dummy_atom_count(row: dict[str, Any]) -> Any:
    """Return scaffold dummy-atom count from record metadata or scaffold string."""

    scaffold_meta = row.get("scaffold_meta") or {}
    if isinstance(scaffold_meta, dict):
        value = scaffold_meta.get("dummy_atom_count")
        if value is not None:
            return value

    scaffold = row.get("scaffold")
    if isinstance(scaffold, dict):
        return scaffold.get("dummy_atom_count")
    if isinstance(scaffold, str):
        count = scaffold.count("*")
        return count if count > 0 else None
    return None


def safe_mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


def quantiles(values: list[int | float]) -> dict[str, float | int | None]:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    def q(p: float) -> float:
        idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return vals[idx]
    return {"n": len(vals), "p50": q(0.50), "p90": q(0.90), "p95": q(0.95), "p99": q(0.99), "max": vals[-1]}


def count_bool(rows: list[dict[str, Any]], key: str) -> int:
    return sum(1 for r in rows if bool(r.get(key)))


def summarize_prediction_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    candidates = [r.get("candidate_canonical") for r in rows if r.get("candidate_canonical")]
    unique = len(set(candidates))
    metrics = {
        "count": n,
        "format_valid_rate": count_bool(rows, "format_valid") / n,
        "RDKit_valid_rate": count_bool(rows, "rdkit_valid") / n,
        "single_component_rate": count_bool(rows, "single_component") / n,
        "scaffold_match_rate": count_bool(rows, "scaffold_match") / n,
        "property_direction_success_rate": count_bool(rows, "property_direction_success") / n,
        "property_threshold_success_rate": count_bool(rows, "property_threshold_success") / n,
        "all_objectives_success_rate": count_bool(rows, "all_objectives_success") / n,
        "copy_source_rate": count_bool(rows, "copy_source") / n,
        "multi_component_rate": count_bool(rows, "multi_component") / n,
        "wrong_direction_rate": count_bool(rows, "wrong_direction") / n,
        "duplicate_rate": 1.0 - unique / max(1, len(candidates)),
        "unique_rate": unique / max(1, len(candidates)),
        "source_similarity_mean": safe_mean([r.get("source_similarity") for r in rows]),
        "heavy_atom_delta_mean": safe_mean([r.get("heavy_atom_delta") for r in rows]),
        "formal_charge_distribution": dict(Counter(str(r.get("formal_charge")) for r in rows if r.get("formal_charge") is not None).most_common()),
    }
    for prop in ["QED", "logP", "TPSA", "HBA", "HBD"]:
        metrics[f"{prop}_mean"] = safe_mean([((r.get("candidate_props") or {}).get(prop)) for r in rows])
    return metrics


def summarize_slices(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {"overall": summarize_prediction_rows(rows)}
    slice_specs = {
        "by_objective_signature": lambda r: r.get("objective_signature") or "none",
        "by_num_objectives": lambda r: str(r.get("num_objectives", "unknown")),
        "by_difficulty": lambda r: r.get("difficulty") or "unknown",
        "by_dummy_atom_count_bucket": lambda r: bucket_dummy_count(scaffold_dummy_atom_count(r)),
    }
    for name, fn in slice_specs.items():
        groups = defaultdict(list)
        for r in rows:
            groups[str(fn(r))].append(r)
        out[name] = {k: summarize_prediction_rows(v) for k, v in groups.items()}
    for flag in ["is_unseen_scaffold", "is_seen_scaffold_unseen_source", "is_test_multi_objective_hard", "is_strict_threshold", "is_hard", "is_soft"]:
        selected = [r for r in rows if bool((r.get("benchmark_flags") or {}).get(flag) or r.get(flag))]
        out[flag] = summarize_prediction_rows(selected)
    return out
