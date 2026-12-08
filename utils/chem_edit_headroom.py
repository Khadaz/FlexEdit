# -*- coding: utf-8 -*-
"""Headroom utilities for bounded molecular property objectives.

This module is intentionally small and additive.  It does not redefine the
paper-style metrics; it only marks when an objective is bounded by the source
property value and can optionally provide a reward-side effective threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from utils.chemistry import normalize_prop_key


@dataclass
class HeadroomConfig:
    enabled: bool = False
    qed_upper_bound: float = 1.0
    qed_lower_bound: float = 0.0
    qed_source_min: float = 0.85
    headroom_fraction: float = 0.8
    min_effective_threshold: float = 0.02
    feasibility_tolerance: float = 1e-6
    tight_ratio: float = 1.5


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def objective_threshold(objective: dict[str, Any]) -> float:
    return float(objective.get("threshold", objective.get("effective_threshold", 0.0)) or 0.0)


def objective_signature_like(objective: dict[str, Any]) -> str:
    prop = normalize_prop_key(objective.get("prop_key", ""))
    direction = str(objective.get("direction", "")).lower()
    threshold = objective.get("threshold", objective.get("effective_threshold", ""))
    return f"{prop}:{direction}:{threshold}"


def bounded_headroom(
    source_props: dict[str, Any],
    objective: dict[str, Any],
    cfg: HeadroomConfig | None = None,
) -> dict[str, Any]:
    """Return bounded-headroom diagnostics for one objective.

    Currently only QED is treated as a bounded property for reward/benchmark
    purposes. logP is unbounded in practice; TPSA/HBA/HBD have chemical limits
    but not a useful universal bound for this benchmark.
    """

    cfg = cfg or HeadroomConfig()
    prop = normalize_prop_key(objective.get("prop_key", ""))
    direction = str(objective.get("direction", "")).lower()
    threshold = objective_threshold(objective)
    source_value = _as_float(source_props.get(prop))
    result: dict[str, Any] = {
        "prop_key": prop,
        "direction": direction,
        "threshold": threshold,
        "source_value": source_value,
        "is_bounded": False,
        "headroom": None,
        "headroom_ratio": None,
        "is_feasible": True,
        "is_tight": False,
        "is_infeasible": False,
        "reason": "unbounded_or_not_configured",
        "effective_threshold": threshold,
        "effective_threshold_reason": "original",
    }
    if source_value is None:
        result.update({"is_feasible": False, "is_infeasible": True, "reason": "missing_source_property"})
        return result

    headroom: float | None = None
    if prop == "QED" and direction == "increase":
        headroom = max(0.0, cfg.qed_upper_bound - source_value)
    elif prop == "QED" and direction == "decrease":
        headroom = max(0.0, source_value - cfg.qed_lower_bound)

    if headroom is None:
        return result

    ratio = None if threshold <= 0.0 else headroom / max(threshold, 1e-12)
    feasible = threshold <= headroom + cfg.feasibility_tolerance
    tight = bool(feasible and ratio is not None and ratio < cfg.tight_ratio)
    result.update(
        {
            "is_bounded": True,
            "headroom": headroom,
            "headroom_ratio": ratio,
            "is_feasible": bool(feasible),
            "is_tight": tight,
            "is_infeasible": not feasible,
            "reason": "bounded_feasible" if feasible else "bounded_infeasible",
        }
    )
    if (
        cfg.enabled
        and prop == "QED"
        and direction == "increase"
        and source_value >= cfg.qed_source_min
        and threshold > headroom + cfg.feasibility_tolerance
    ):
        effective = max(cfg.min_effective_threshold, cfg.headroom_fraction * max(headroom, 0.0))
        effective = min(threshold, effective)
        result.update(
            {
                "effective_threshold": effective,
                "effective_threshold_reason": "qed_headroom_adjusted",
            }
        )
    return result


def evaluate_objective_headrooms(
    source_props: dict[str, Any],
    objectives: list[dict[str, Any]],
    cfg: HeadroomConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or HeadroomConfig()
    objective_reports = [bounded_headroom(source_props, obj, cfg) for obj in objectives or []]
    bounded = [r for r in objective_reports if r["is_bounded"]]
    infeasible = [r for r in objective_reports if r["is_infeasible"]]
    tight = [r for r in objective_reports if r["is_tight"]]
    adjusted = [r for r in objective_reports if r.get("effective_threshold_reason") != "original"]
    return {
        "config": asdict(cfg),
        "objectives": objective_reports,
        "has_bounded_objective": bool(bounded),
        "has_infeasible_objective": bool(infeasible),
        "has_tight_objective": bool(tight),
        "has_headroom_adjusted_threshold": bool(adjusted),
        "all_objectives_feasible": bool(objective_reports) and not infeasible,
        "num_objectives": len(objective_reports),
        "num_bounded_objectives": len(bounded),
        "num_infeasible_objectives": len(infeasible),
        "num_tight_objectives": len(tight),
    }


def apply_headroom_effective_thresholds(
    source_props: dict[str, Any],
    objectives: list[dict[str, Any]],
    cfg: HeadroomConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return copied objectives with reward-side effective thresholds applied."""

    cfg = cfg or HeadroomConfig()
    report = evaluate_objective_headrooms(source_props, objectives, cfg)
    adjusted: list[dict[str, Any]] = []
    for obj, h in zip(objectives or [], report["objectives"]):
        copied = dict(obj)
        copied["headroom_original_threshold"] = objective_threshold(obj)
        copied["headroom_effective_threshold"] = float(h["effective_threshold"])
        copied["headroom_effective_threshold_reason"] = h["effective_threshold_reason"]
        if h["effective_threshold_reason"] != "original":
            copied["effective_threshold"] = float(h["effective_threshold"])
        adjusted.append(copied)
    return adjusted, report

