# -*- coding: utf-8 -*-
"""FLEX-Edit reward for GRPO and candidate selection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

from utils.chem_edit_external_metrics import (
    LOOSE_THRESHOLDS,
    STRICT_THRESHOLDS,
    compute_candidate_metrics,
    external_threshold_success,
    namespaced_token_leak,
    repetition_loop,
    signed_delta,
)
from utils.chem_edit_headroom import HeadroomConfig, apply_headroom_effective_thresholds
from utils.chemistry import DEFAULT_PROP_SCALES, canonical_smiles, compute_properties, normalize_prop_key


@dataclass
class RewardConfig:
    scaffold_mismatch_reward: float = -1.5
    flexible_scaffold_match_bonus: float = 0.15
    loose_hit_bonus: float = 0.6
    strict_hit_bonus: float = 1.2
    all_loose_success_bonus: float = 0.8
    all_strict_success_bonus: float = 2.5
    signed_delta_weight: float = 0.45
    strict_margin_weight: float = 0.8
    partial_fail_penalty: float = 0.35
    wrong_direction_penalty: float = 0.8
    wrong_direction_penalty_per_obj: float = 0.8
    insufficient_penalty: float = 0.25
    qed_increase_insufficient_penalty: float = 0.8
    qed_increase_margin_exponent: float = 2.0
    qed_increase_strict_margin_weight: float = 0.8
    qed_decrease_nonpositive_penalty: float = 0.8
    qed_decrease_insufficient_penalty: float = 0.8
    qed_decrease_insufficient_signed_weight: float = 0.15
    qed_decrease_insufficient_margin_weight: float = 0.2
    copy_penalty: float = 1.2
    low_similarity_penalty: float = 1.0
    large_edit_penalty: float = 1.0
    logp_tpsa_source_similarity_threshold: float = 0.25
    logp_tpsa_low_similarity_penalty: float = 2.5
    logp_tpsa_negative_heavy_delta_threshold: float = -8.0
    logp_tpsa_abs_heavy_delta_threshold: float = 12.0
    logp_tpsa_heavy_delta_penalty: float = 2.0
    logp_tpsa_no_scaffold_unrelated_penalty: float = 1.5
    logp_tpsa_source_related_reward_cap: float = -1.0
    logp_tpsa_no_scaffold_unrelated_reward_cap: float = -2.0
    logp_increase_large_edit_soft_threshold: float = 8.0
    logp_increase_large_edit_hard_threshold: float = 12.0
    logp_increase_large_edit_soft_penalty: float = 1.0
    logp_increase_large_edit_hard_penalty: float = 2.0
    logp_increase_large_edit_reward_cap: float = -1.0
    logp_hba_hbd_large_edit_extra_penalty: float = 0.5
    qed_decrease_large_edit_soft_threshold: float = 8.0
    qed_decrease_large_edit_hard_threshold: float = 12.0
    qed_decrease_large_edit_soft_penalty: float = 1.0
    qed_decrease_large_edit_hard_penalty: float = 2.0
    qed_decrease_large_edit_reward_cap: float = -1.0
    charge_delta_penalty: float = 0.8
    extreme_charge_penalty: float = 1.0
    multi_obj_min_weight: float = 0.6
    multi_obj_mean_weight: float = 0.4
    tpsa_decrease_unchanged_penalty: float = 0.8
    tpsa_decrease_unchanged_epsilon: float = 1e-6
    tpsa_decrease_strict_insufficient_penalty: float = 0.85
    tpsa_decrease_insufficient_signed_weight: float = 0.15
    tpsa_decrease_insufficient_margin_weight: float = 0.2
    multi_objective_partial_fail_penalty: float = 0.3
    logp_tpsa_one_objective_penalty: float = 0.8
    tpsa_logp_one_objective_penalty: float = 0.6
    logp_tpsa_one_objective_wrong_direction_extra_penalty: float = 0.0
    logp_tpsa_one_objective_insufficient_extra_penalty: float = 0.0
    tpsa_logp_one_objective_wrong_direction_extra_penalty: float = 0.0
    tpsa_logp_one_objective_insufficient_extra_penalty: float = 0.0
    logp_hba_one_objective_penalty: float = 0.7
    logp_hbd_one_objective_penalty: float = 0.7
    hba_logp_one_objective_penalty: float = 0.8
    hbd_logp_one_objective_penalty: float = 0.9
    disable_locality_penalties: bool = False
    enable_qed_headroom_reward: bool = False
    qed_headroom_source_min: float = 0.85
    qed_headroom_fraction: float = 0.8
    qed_headroom_min_effective_threshold: float = 0.02
    qed_headroom_upper_bound: float = 1.0


def _scale_for(prop: str, prop_scales: dict[str, Any] | None) -> float:
    if not prop_scales:
        return float(DEFAULT_PROP_SCALES.get(prop, 1.0))
    entry = prop_scales.get(prop, DEFAULT_PROP_SCALES.get(prop, 1.0))
    if isinstance(entry, dict):
        return float(entry.get("delta_scale", DEFAULT_PROP_SCALES.get(prop, 1.0)))
    return float(entry)


def _objective_id(index: int, objective: dict[str, Any]) -> str:
    prop = normalize_prop_key(objective.get("prop_key", ""))
    direction = str(objective.get("direction", "")).lower()
    threshold = objective.get("threshold", objective.get("effective_threshold", ""))
    return f"{index}:{prop}:{direction}:{threshold}"


def _weighted_blend(scores: list[float], cfg: RewardConfig) -> float:
    if not scores:
        return 0.0
    total = max(cfg.multi_obj_mean_weight + cfg.multi_obj_min_weight, 1e-6)
    mean_w = cfg.multi_obj_mean_weight / total
    min_w = cfg.multi_obj_min_weight / total
    return mean_w * (sum(scores) / len(scores)) + min_w * min(scores)


def _has_prop_direction(objectives: list[dict[str, Any]] | None, prop: str, direction: str) -> bool:
    target_prop = normalize_prop_key(prop)
    target_direction = str(direction).lower()
    for objective in objectives or []:
        if normalize_prop_key(objective.get("prop_key", "")) == target_prop and str(objective.get("direction", "")).lower() == target_direction:
            return True
    return False


def _is_logp_tpsa_decrease_task(objectives: list[dict[str, Any]] | None) -> bool:
    return _has_prop_direction(objectives, "logP", "decrease") and _has_prop_direction(objectives, "TPSA", "decrease")


def _is_logp_increase_task(objectives: list[dict[str, Any]] | None) -> bool:
    return _has_prop_direction(objectives, "logP", "increase")


def _is_qed_decrease_task(objectives: list[dict[str, Any]] | None) -> bool:
    return _has_prop_direction(objectives, "QED", "decrease")


def _is_logp_increase_hba_hbd_task(objectives: list[dict[str, Any]] | None) -> bool:
    return _has_prop_direction(objectives, "logP", "increase") and (
        _has_prop_direction(objectives, "HBA", "increase")
        or _has_prop_direction(objectives, "HBD", "increase")
    )


def _safe_float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
        if math.isnan(out):
            return None
        return out
    except (TypeError, ValueError):
        return None


def reward_config_from_args(args: Any, explicit_arg_names: set[str] | None = None) -> RewardConfig:
    names = vars(args) if explicit_arg_names is None else explicit_arg_names
    values = {
        field.name: getattr(args, field.name)
        for field in fields(RewardConfig)
        if field.name in names
    }
    return RewardConfig(**values)


def explicit_arg_names_from_argv(argv: list[str]) -> set[str]:
    """Return the names of explicitly supplied command-line options."""

    names: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        name = token[2:].split("=", 1)[0].strip().replace("-", "_")
        if name:
            names.add(name)
    return names


def add_reward_args(parser: Any) -> Any:
    group = parser.add_argument_group("FLEX-Edit reward")
    for field in fields(RewardConfig):
        option = f"--{field.name}"
        if isinstance(field.default, bool):
            group.add_argument(option, action="store_true", default=field.default)
        else:
            group.add_argument(option, type=float, default=field.default)
    return parser


def compute_edit_reward(
    *,
    cand_smiles: str | None,
    parse_info: dict[str, Any],
    source_smiles: str,
    source_props: dict[str, Any],
    scaffold: str,
    objectives: list[dict[str, Any]],
    constraint_mode: str | None = None,
    scaffold_meta: dict[str, Any] | None = None,
    prop_scales: dict[str, Any] | None = None,
    generated_text: str | None = None,
    config: RewardConfig | None = None,
    **overrides: Any,
) -> tuple[float, dict[str, Any]]:
    cfg = config or RewardConfig()
    for key, value in overrides.items():
        if hasattr(cfg, key) and value is not None:
            setattr(cfg, key, value)

    raw_text = generated_text or (parse_info or {}).get("raw_text") or ""
    leak = namespaced_token_leak(raw_text)
    repetition = repetition_loop(raw_text, cand_smiles)
    info: dict[str, Any] = {
        "format_invalid": False,
        "rdkit_invalid": False,
        "multi_component": False,
        "scaffold_mismatch": False,
        "copy_source": False,
        "all_objectives_success": False,
        "complete_edit_success": False,
        "property_hack": False,
        "any_wrong_direction": False,
        "namespaced_token_leak": bool(leak),
        "repetition_loop": bool(repetition),
        "hit_loose": False,
        "hit_strict": False,
        "single_hit_loose": False,
        "single_hit_strict": False,
        "multi_hit_loose": False,
        "multi_hit_strict": False,
        "strict_insufficient": False,
        "signed_deltas": {},
        "objective_rewards": {},
        "reward_config": asdict(cfg),
    }

    if not (parse_info or {}).get("format_valid") or not cand_smiles:
        info["format_invalid"] = True
        return -3.0, info
    if leak or repetition:
        return -3.0, info

    cand_canon = canonical_smiles(cand_smiles)
    if cand_canon is None:
        info["rdkit_invalid"] = True
        return -2.5, info
    if "." in cand_canon:
        info["multi_component"] = True
        return -2.0, info

    source_canon = canonical_smiles(source_smiles)
    src_props = compute_properties(source_canon) if source_canon else {}
    src_props.update(source_props or {})
    cand_props = compute_properties(cand_canon) or {}
    reward_objectives, headroom_report = apply_headroom_effective_thresholds(
        src_props,
        objectives or [],
        HeadroomConfig(
            enabled=bool(cfg.enable_qed_headroom_reward),
            qed_upper_bound=float(cfg.qed_headroom_upper_bound),
            qed_source_min=float(cfg.qed_headroom_source_min),
            headroom_fraction=float(cfg.qed_headroom_fraction),
            min_effective_threshold=float(cfg.qed_headroom_min_effective_threshold),
        ),
    )
    metrics = compute_candidate_metrics(
        source_smiles=source_canon or source_smiles,
        candidate_smiles=cand_canon,
        scaffold=scaffold,
        objectives=objectives,
        source_props=src_props,
        candidate_props=cand_props,
        parse_info=parse_info,
        generated_text=raw_text,
        constraint_mode=constraint_mode,
        scaffold_meta=scaffold_meta or {},
    )
    n_obj = int(metrics.get("num_objectives") or len(objectives or []))
    info.update(
        {
            "candidate_canonical": cand_canon,
            "candidate_props": cand_props,
            "scaffold_match": bool(metrics["same_scaffold_attachment"]),
            "constraint_mode": metrics.get("constraint_mode"),
            "scaffold_type": metrics.get("scaffold_type"),
            "scaffold_required": bool(metrics.get("scaffold_required", True)),
            "scaffold_preferred": bool(metrics.get("scaffold_preferred", True)),
            "scaffold_satisfied": bool(metrics.get("scaffold_satisfied", metrics["same_scaffold_attachment"])),
            "copy_source": bool(metrics["copy_source"]),
            "source_similarity": metrics.get("source_similarity"),
            "heavy_atom_delta": metrics.get("heavy_atom_delta"),
            "formal_charge_delta": metrics.get("formal_charge_delta"),
            "formal_charge": metrics.get("formal_charge"),
            "benchmark_headroom": headroom_report,
            "headroom_has_infeasible_objective": bool(headroom_report.get("has_infeasible_objective")),
            "headroom_has_tight_objective": bool(headroom_report.get("has_tight_objective")),
            "headroom_has_adjusted_threshold": bool(headroom_report.get("has_headroom_adjusted_threshold")),
            "hit_loose": bool(metrics["hit_loose"]),
            "hit_strict": bool(metrics["hit_strict"]),
            "single_hit_loose": bool(n_obj == 1 and metrics["hit_loose"]),
            "single_hit_strict": bool(n_obj == 1 and metrics["hit_strict"]),
            "multi_hit_loose": bool(n_obj > 1 and metrics["hit_loose"]),
            "multi_hit_strict": bool(n_obj > 1 and metrics["hit_strict"]),
            "property_hack": bool(metrics["property_hack"]),
            "low_similarity_lt_0.25": bool(metrics["low_similarity_lt_0.25"]),
            "large_heavy_delta": bool(metrics["large_heavy_delta"]),
            "large_charge_delta": bool(metrics["large_charge_delta"]),
            "extreme_charge": bool(metrics["extreme_charge"]),
        }
    )

    scaffold_required = bool(metrics.get("scaffold_required", True))
    scaffold_preferred = bool(metrics.get("scaffold_preferred", True))
    if scaffold_required and not metrics["same_scaffold_attachment"]:
        info["scaffold_mismatch"] = True
        return float(cfg.scaffold_mismatch_reward), info

    reward = 0.2
    if (not scaffold_required) and scaffold_preferred and metrics["same_scaffold_attachment"]:
        reward += cfg.flexible_scaffold_match_bonus
    if info["copy_source"]:
        reward -= cfg.copy_penalty

    objective_rewards: list[float] = []
    reward_strict_success_flags: list[bool] = []
    objective_prompt_success_by_prop_direction: dict[tuple[str, str], bool] = {}
    objective_prompt_delta_by_prop_direction: dict[tuple[str, str], float] = {}
    objective_prompt_threshold_by_prop_direction: dict[tuple[str, str], float] = {}
    wrong_direction = False
    strict_insufficient = False
    tpsa_decrease_unchanged = False
    signed_deltas: dict[str, float | None] = {}
    for idx, objective in enumerate(reward_objectives or []):
        prop = normalize_prop_key(objective.get("prop_key", ""))
        direction = str(objective.get("direction", "")).lower()
        key = _objective_id(idx, objective)
        delta = signed_delta(src_props, cand_props, objective)
        signed_deltas[key] = delta
        if delta is None or (isinstance(delta, float) and math.isnan(delta)):
            obj_reward = -cfg.wrong_direction_penalty_per_obj
            objective_rewards.append(obj_reward)
            reward_strict_success_flags.append(False)
            info["objective_rewards"][key] = obj_reward
            continue

        delta_f = float(delta)
        loose_threshold = float(LOOSE_THRESHOLDS.get(prop, 0.0))
        external_strict_threshold = float(STRICT_THRESHOLDS.get(prop, 0.0))
        reward_strict_threshold = external_strict_threshold
        if bool(cfg.enable_qed_headroom_reward) and objective.get("headroom_effective_threshold_reason") != "original":
            reward_strict_threshold = min(external_strict_threshold, float(objective.get("headroom_effective_threshold", external_strict_threshold)))
        loose_success = external_threshold_success(delta_f, loose_threshold)
        reward_strict_success = external_threshold_success(delta_f, reward_strict_threshold)
        prompt_threshold = float(objective.get("threshold", objective.get("effective_threshold", 0.0)) or 0.0)
        prompt_success = external_threshold_success(delta_f, prompt_threshold)
        is_qed_increase_strict = bool(prop == "QED" and direction == "increase" and external_strict_threshold >= 0.1)
        is_qed_decrease_prompt_strict = bool(prop == "QED" and direction == "decrease" and prompt_threshold >= 0.1)
        is_tpsa_decrease_prompt_strict = bool(prop == "TPSA" and direction == "decrease" and prompt_threshold >= 10.0)
        is_tpsa_decrease_unchanged = bool(
            prop == "TPSA"
            and direction == "decrease"
            and 0.0 <= delta_f <= cfg.tpsa_decrease_unchanged_epsilon
        )
        if is_tpsa_decrease_unchanged:
            tpsa_decrease_unchanged = True
        scale = max(_scale_for(prop, prop_scales), 1e-6)
        signed_shape = max(-1.0, min(1.0, delta_f / scale)) * cfg.signed_delta_weight
        if is_qed_decrease_prompt_strict and delta_f <= 0.0:
            if delta_f < 0.0:
                wrong_direction = True
            strict_insufficient = True
            obj_reward = -cfg.qed_decrease_nonpositive_penalty
        elif is_tpsa_decrease_prompt_strict and delta_f <= cfg.tpsa_decrease_unchanged_epsilon:
            if delta_f < 0.0:
                wrong_direction = True
            strict_insufficient = True
            obj_reward = -cfg.tpsa_decrease_strict_insufficient_penalty
        else:
            if is_qed_decrease_prompt_strict and 0.0 < delta_f < reward_strict_threshold:
                margin_ratio = max(0.0, min(1.0, delta_f / max(reward_strict_threshold, 1e-6)))
                obj_reward = (
                    signed_shape * cfg.qed_decrease_insufficient_signed_weight
                    + margin_ratio * cfg.qed_decrease_insufficient_margin_weight
                    - cfg.qed_decrease_insufficient_penalty
                )
                strict_insufficient = True
            elif is_tpsa_decrease_prompt_strict and 0.0 < delta_f < reward_strict_threshold:
                margin_ratio = max(0.0, min(1.0, delta_f / max(reward_strict_threshold, 1e-6)))
                obj_reward = (
                    signed_shape * cfg.tpsa_decrease_insufficient_signed_weight
                    + margin_ratio * cfg.tpsa_decrease_insufficient_margin_weight
                    - cfg.tpsa_decrease_strict_insufficient_penalty
                )
                strict_insufficient = True
            elif delta_f < 0.0:
                wrong_direction = True
                obj_reward = -cfg.wrong_direction_penalty_per_obj
            elif reward_strict_threshold > 0.0:
                margin_ratio = max(0.0, min(1.0, delta_f / reward_strict_threshold))
                if is_qed_increase_strict and not reward_strict_success:
                    strict_margin = (margin_ratio ** max(cfg.qed_increase_margin_exponent, 1.0)) * cfg.qed_increase_strict_margin_weight
                else:
                    strict_margin = margin_ratio * cfg.strict_margin_weight
            else:
                strict_margin = cfg.strict_margin_weight if delta_f > 0.0 else 0.0
            if (
                not (is_qed_decrease_prompt_strict and 0.0 < delta_f < reward_strict_threshold)
                and not (is_tpsa_decrease_prompt_strict and 0.0 < delta_f < reward_strict_threshold)
                and delta_f >= 0.0
            ):
                obj_reward = signed_shape + strict_margin
                if loose_success:
                    obj_reward += cfg.loose_hit_bonus
                else:
                    obj_reward -= cfg.insufficient_penalty
                if reward_strict_success:
                    obj_reward += cfg.strict_hit_bonus
                else:
                    strict_insufficient = True
                    if is_qed_increase_strict and delta_f > 0.0:
                        obj_reward -= cfg.qed_increase_insufficient_penalty
                    else:
                        obj_reward -= cfg.insufficient_penalty
                if is_tpsa_decrease_unchanged:
                    obj_reward -= cfg.tpsa_decrease_unchanged_penalty
        objective_rewards.append(float(obj_reward))
        reward_strict_success_flags.append(bool(reward_strict_success))
        objective_prompt_success_by_prop_direction[(prop, direction)] = bool(prompt_success)
        objective_prompt_delta_by_prop_direction[(prop, direction)] = float(delta_f)
        objective_prompt_threshold_by_prop_direction[(prop, direction)] = float(prompt_threshold)
        info["objective_rewards"][key] = float(obj_reward)

    logp_tpsa_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("logP", "decrease"))
        and ("TPSA", "decrease") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("TPSA", "decrease"))
    )
    tpsa_logp_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("TPSA", "decrease"))
        and ("logP", "decrease") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("logP", "decrease"))
    )
    multi_objective_partial_fail = bool(
        len(objective_prompt_success_by_prop_direction) > 1
        and any(objective_prompt_success_by_prop_direction.values())
        and not all(objective_prompt_success_by_prop_direction.values())
    )
    logp_hba_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("logP", "increase"))
        and ("HBA", "increase") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("HBA", "increase"))
    )
    logp_hbd_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("logP", "increase"))
        and ("HBD", "increase") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("HBD", "increase"))
    )
    hba_logp_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("HBA", "increase"))
        and ("logP", "increase") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("logP", "increase"))
    )
    hbd_logp_one_objective_fail = bool(
        objective_prompt_success_by_prop_direction.get(("HBD", "increase"))
        and ("logP", "increase") in objective_prompt_success_by_prop_direction
        and not objective_prompt_success_by_prop_direction.get(("logP", "increase"))
    )

    def _failed_objective_error_type(prop: str, direction: str) -> str | None:
        key = (normalize_prop_key(prop), str(direction).lower())
        if key not in objective_prompt_success_by_prop_direction:
            return None
        if objective_prompt_success_by_prop_direction.get(key):
            return None
        delta = objective_prompt_delta_by_prop_direction.get(key)
        threshold = objective_prompt_threshold_by_prop_direction.get(key, 0.0)
        if delta is None or math.isnan(float(delta)):
            return "missing"
        if float(delta) <= 0.0:
            return "wrong_direction"
        if float(delta) <= float(threshold):
            return "insufficient"
        return "failed"

    logp_tpsa_fail_type = _failed_objective_error_type("TPSA", "decrease") if logp_tpsa_one_objective_fail else None
    tpsa_logp_fail_type = _failed_objective_error_type("logP", "decrease") if tpsa_logp_one_objective_fail else None
    logp_tpsa_one_objective_wrong_direction = bool(logp_tpsa_fail_type == "wrong_direction")
    logp_tpsa_one_objective_insufficient = bool(logp_tpsa_fail_type == "insufficient")
    tpsa_logp_one_objective_wrong_direction = bool(tpsa_logp_fail_type == "wrong_direction")
    tpsa_logp_one_objective_insufficient = bool(tpsa_logp_fail_type == "insufficient")

    if multi_objective_partial_fail:
        reward -= cfg.multi_objective_partial_fail_penalty
    if logp_tpsa_one_objective_fail:
        reward -= cfg.logp_tpsa_one_objective_penalty
        if logp_tpsa_one_objective_wrong_direction:
            reward -= cfg.logp_tpsa_one_objective_wrong_direction_extra_penalty
        elif logp_tpsa_one_objective_insufficient:
            reward -= cfg.logp_tpsa_one_objective_insufficient_extra_penalty
    if tpsa_logp_one_objective_fail:
        reward -= cfg.tpsa_logp_one_objective_penalty
        if tpsa_logp_one_objective_wrong_direction:
            reward -= cfg.tpsa_logp_one_objective_wrong_direction_extra_penalty
        elif tpsa_logp_one_objective_insufficient:
            reward -= cfg.tpsa_logp_one_objective_insufficient_extra_penalty
    if logp_hba_one_objective_fail:
        reward -= cfg.logp_hba_one_objective_penalty
    if logp_hbd_one_objective_fail:
        reward -= cfg.logp_hbd_one_objective_penalty
    if hba_logp_one_objective_fail:
        reward -= cfg.hba_logp_one_objective_penalty
    if hbd_logp_one_objective_fail:
        reward -= cfg.hbd_logp_one_objective_penalty
    reward += _weighted_blend(objective_rewards, cfg)
    reward_hit_strict = bool(reward_strict_success_flags) and all(reward_strict_success_flags)
    if info["hit_loose"]:
        reward += cfg.all_loose_success_bonus
    else:
        reward -= cfg.partial_fail_penalty
    if reward_hit_strict:
        reward += cfg.all_strict_success_bonus
    else:
        reward -= cfg.partial_fail_penalty
    if wrong_direction:
        reward -= cfg.wrong_direction_penalty

    effective_objectives = reward_objectives or objectives
    is_logp_tpsa_decrease = _is_logp_tpsa_decrease_task(effective_objectives)
    is_logp_increase = _is_logp_increase_task(effective_objectives)
    is_logp_increase_hba_hbd = _is_logp_increase_hba_hbd_task(effective_objectives)
    is_qed_decrease = _is_qed_decrease_task(effective_objectives)
    sim = metrics.get("source_similarity")
    heavy_delta = metrics.get("heavy_atom_delta")
    heavy_delta_f = _safe_float_or_none(heavy_delta)
    logp_tpsa_low_similarity = bool(
        is_logp_tpsa_decrease
        and sim is not None
        and float(sim) < float(cfg.logp_tpsa_source_similarity_threshold)
    )
    logp_tpsa_heavy_delta_violation = bool(
        is_logp_tpsa_decrease
        and heavy_delta is not None
        and (
            float(heavy_delta) < float(cfg.logp_tpsa_negative_heavy_delta_threshold)
            or abs(float(heavy_delta)) > float(cfg.logp_tpsa_abs_heavy_delta_threshold)
        )
    )
    logp_tpsa_unrelated_replacement = bool(
        is_logp_tpsa_decrease
        and str(metrics.get("constraint_mode") or "") == "no_scaffold"
        and (logp_tpsa_low_similarity or logp_tpsa_heavy_delta_violation)
    )
    if not cfg.disable_locality_penalties and is_logp_tpsa_decrease:
        if logp_tpsa_low_similarity:
            reward -= cfg.logp_tpsa_low_similarity_penalty
        if logp_tpsa_heavy_delta_violation:
            reward -= cfg.logp_tpsa_heavy_delta_penalty
        if logp_tpsa_unrelated_replacement:
            reward -= cfg.logp_tpsa_no_scaffold_unrelated_penalty
        if logp_tpsa_low_similarity or logp_tpsa_heavy_delta_violation:
            reward = min(reward, cfg.logp_tpsa_source_related_reward_cap)
        if logp_tpsa_unrelated_replacement:
            reward = min(reward, cfg.logp_tpsa_no_scaffold_unrelated_reward_cap)

    logp_increase_large_edit_soft = bool(
        is_logp_increase
        and heavy_delta_f is not None
        and heavy_delta_f > float(cfg.logp_increase_large_edit_soft_threshold)
    )
    logp_increase_large_edit_hard = bool(
        is_logp_increase
        and heavy_delta_f is not None
        and heavy_delta_f > float(cfg.logp_increase_large_edit_hard_threshold)
    )
    logp_hba_hbd_large_edit_extra = bool(is_logp_increase_hba_hbd and logp_increase_large_edit_soft)
    qed_decrease_large_edit_soft = bool(
        is_qed_decrease
        and heavy_delta_f is not None
        and heavy_delta_f > float(cfg.qed_decrease_large_edit_soft_threshold)
    )
    qed_decrease_large_edit_hard = bool(
        is_qed_decrease
        and heavy_delta_f is not None
        and heavy_delta_f > float(cfg.qed_decrease_large_edit_hard_threshold)
    )
    if not cfg.disable_locality_penalties:
        if logp_increase_large_edit_soft:
            reward -= cfg.logp_increase_large_edit_soft_penalty
        if logp_increase_large_edit_hard:
            reward -= cfg.logp_increase_large_edit_hard_penalty
            reward = min(reward, cfg.logp_increase_large_edit_reward_cap)
        if logp_hba_hbd_large_edit_extra:
            reward -= cfg.logp_hba_hbd_large_edit_extra_penalty
        if qed_decrease_large_edit_soft:
            reward -= cfg.qed_decrease_large_edit_soft_penalty
        if qed_decrease_large_edit_hard:
            reward -= cfg.qed_decrease_large_edit_hard_penalty
            reward = min(reward, cfg.qed_decrease_large_edit_reward_cap)

    if not cfg.disable_locality_penalties:
        if metrics["low_similarity_lt_0.25"]:
            reward -= cfg.low_similarity_penalty
        if metrics["large_heavy_delta"]:
            reward -= cfg.large_edit_penalty
        if metrics["large_charge_delta"]:
            reward -= cfg.charge_delta_penalty
        if metrics["extreme_charge"]:
            reward -= cfg.extreme_charge_penalty

    info["signed_deltas"] = signed_deltas
    info["tpsa_decrease_unchanged"] = bool(tpsa_decrease_unchanged)
    info["multi_objective_partial_fail"] = bool(multi_objective_partial_fail)
    info["logp_decrease_pass_tpsa_decrease_fail"] = bool(logp_tpsa_one_objective_fail)
    info["tpsa_decrease_pass_logp_decrease_fail"] = bool(tpsa_logp_one_objective_fail)
    info["logp_decrease_pass_tpsa_decrease_wrong_direction"] = bool(logp_tpsa_one_objective_wrong_direction)
    info["logp_decrease_pass_tpsa_decrease_insufficient"] = bool(logp_tpsa_one_objective_insufficient)
    info["tpsa_decrease_pass_logp_decrease_wrong_direction"] = bool(tpsa_logp_one_objective_wrong_direction)
    info["tpsa_decrease_pass_logp_decrease_insufficient"] = bool(tpsa_logp_one_objective_insufficient)
    info["logp_tpsa_one_objective_fail_type"] = logp_tpsa_fail_type
    info["tpsa_logp_one_objective_fail_type"] = tpsa_logp_fail_type
    info["logp_increase_pass_hba_increase_fail"] = bool(logp_hba_one_objective_fail)
    info["logp_increase_pass_hbd_increase_fail"] = bool(logp_hbd_one_objective_fail)
    info["hba_increase_pass_logp_increase_fail"] = bool(hba_logp_one_objective_fail)
    info["hbd_increase_pass_logp_increase_fail"] = bool(hbd_logp_one_objective_fail)
    info["is_logp_tpsa_decrease_task"] = bool(is_logp_tpsa_decrease)
    info["is_logp_increase_task"] = bool(is_logp_increase)
    info["is_logp_increase_hba_hbd_task"] = bool(is_logp_increase_hba_hbd)
    info["is_qed_decrease_task"] = bool(is_qed_decrease)
    info["logp_tpsa_low_similarity"] = bool(logp_tpsa_low_similarity)
    info["logp_tpsa_heavy_delta_violation"] = bool(logp_tpsa_heavy_delta_violation)
    info["logp_tpsa_unrelated_replacement"] = bool(logp_tpsa_unrelated_replacement)
    info["logp_increase_large_edit_soft"] = bool(logp_increase_large_edit_soft)
    info["logp_increase_large_edit_hard"] = bool(logp_increase_large_edit_hard)
    info["logp_hba_hbd_large_edit_extra"] = bool(logp_hba_hbd_large_edit_extra)
    info["qed_decrease_large_edit_soft"] = bool(qed_decrease_large_edit_soft)
    info["qed_decrease_large_edit_hard"] = bool(qed_decrease_large_edit_hard)
    info["reward_hit_strict"] = bool(reward_hit_strict)
    info["reward_all_objectives_success"] = bool(reward_hit_strict)
    info["all_objectives_success"] = bool(info["hit_strict"])
    info["any_wrong_direction"] = bool(wrong_direction or metrics["wrong_direction"])
    info["strict_insufficient"] = bool(strict_insufficient or metrics["insufficient_magnitude"])
    info["property_hack"] = bool(
        (not cfg.disable_locality_penalties)
        and (
            metrics["low_similarity_lt_0.25"]
            or metrics["large_heavy_delta"]
            or metrics["large_charge_delta"]
            or metrics["extreme_charge"]
            or logp_tpsa_low_similarity
            or logp_tpsa_heavy_delta_violation
            or logp_tpsa_unrelated_replacement
            or logp_increase_large_edit_soft
            or logp_increase_large_edit_hard
            or logp_hba_hbd_large_edit_extra
            or qed_decrease_large_edit_soft
            or qed_decrease_large_edit_hard
        )
    )
    info["complete_edit_success"] = bool(
        metrics["format_valid"]
        and metrics["rdkit_valid"]
        and metrics["single_component"]
        and metrics.get("scaffold_satisfied", metrics["same_scaffold_attachment"])
        and info["hit_strict"]
        and not info["copy_source"]
        and not info["property_hack"]
    )
    return float(reward), info
