"""Deterministic 8-quarter museum policy & departmental ontology-drift simulator."""

from __future__ import annotations

from dataclasses import replace

from museum_policy_sim.ontology import ONTOLOGY_CATALOG, detect_ontology_drifts
from museum_policy_sim.schema import (
    BoardObjective,
    BreachEvent,
    MuseumInitialState,
    PolicyPatch,
    PolicySpec,
    QuarterMetrics,
    SimulationResult,
)

# Hard institutional failure thresholds evaluated every quarter Q1..Q8
THRESHOLDS: dict[str, float] = {
    "budget_starvation": 0.20,  # unrestricted_reserve_ratio < 0.20
    "conservation_bottleneck": 2.50,  # conservation_backlog_quarters > 2.50
    "storage_overflow": 0.92,  # storage_utilization > 0.92
    "donor_flight": 45.0,  # donor_goodwill < 45.0
    "provenance_compliance_breach": 68.0,  # provenance_audit_risk > 68.0
    "gallery_stagnation": 0.35,  # exhibition_rotation_rate < 0.35
}

POLICY_BOUNDS: dict[str, tuple[float, float]] = {
    "regional_quota_pct": (0.0, 0.80),
    "quota_phase_in_quarters": (0, 4),
    "max_gift_display_lock_years": (0, 10),
    "conservation_gate_hours": (5, 40),
    "conservation_temp_staff_budget_pct": (0.0, 0.25),
    "provenance_tier_strictness": (0.2, 1.0),
    "storage_freeze_threshold_pct": (0.75, 0.98),
    "deaccession_direct_care_share": (0.0, 0.60),
}


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _dept_def(
    dept_ontologies: dict[str, dict[str, str]],
    dept: str,
    term: str,
):
    spec = ONTOLOGY_CATALOG[term]
    def_id = dept_ontologies.get(dept, {}).get(term, spec.recommended_canonical)
    if def_id not in spec.definitions:
        def_id = spec.recommended_canonical
    return spec.definitions[def_id]


def apply_policy_patch(
    policy: PolicySpec,
    department_ontologies: dict[str, dict[str, str]],
    patch: PolicyPatch,
) -> tuple[PolicySpec, dict[str, dict[str, str]]]:
    """Apply canonical ontology definitions and bounded policy lever overrides."""
    new_ontologies = {dept: dict(mapping) for dept, mapping in department_ontologies.items()}
    for term, def_id in patch.canonical_definitions.items():
        spec = ONTOLOGY_CATALOG.get(term)
        if spec is None or def_id not in spec.definitions:
            continue
        for dept in spec.relevant_departments:
            if dept in new_ontologies:
                new_ontologies[dept][term] = def_id

    policy_kwargs: dict[str, float | int] = {}
    for field_name, value in patch.policy_overrides.items():
        if field_name not in POLICY_BOUNDS:
            continue
        low, high = POLICY_BOUNDS[field_name]
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        clamped = _clamp(numeric, low, high)
        if field_name in ("quota_phase_in_quarters", "max_gift_display_lock_years", "conservation_gate_hours"):
            policy_kwargs[field_name] = int(round(clamped))
        else:
            policy_kwargs[field_name] = round(clamped, 4)

    new_policy = replace(policy, **policy_kwargs)
    return new_policy, new_ontologies


def simulate_policy(
    initial: MuseumInitialState,
    policy: PolicySpec,
    department_ontologies: dict[str, dict[str, str]],
    active_terms: tuple[str, ...],
    board_objective: BoardObjective,
    num_quarters: int = 8,
) -> SimulationResult:
    """Run a deterministic 8-quarter institutional simulation with ontology-drift feedback."""
    drifts = detect_ontology_drifts(department_ontologies, active_terms)
    drift_by_term: dict[str, int] = {}
    for d in drifts:
        drift_by_term[d.term] = drift_by_term.get(d.term, 0) + 1

    # Mutable state tracked across Q1..Q8
    reserve_k = initial.unrestricted_reserve_k
    backlog_hrs = initial.conservation_backlog_hours
    storage_used = float(initial.storage_used_works)
    donor_goodwill = initial.donor_goodwill
    prov_risk = initial.baseline_provenance_risk
    rotation_rate = initial.baseline_rotation_rate
    cumulative_acquired = 0.0
    cumulative_regional = 0.0
    total_rejected_gifts = 0.0

    # Department-specific definitions actually executed by each owner
    cur_reg = _dept_def(department_ontologies, "curatorial", "regional_artist")
    dev_reg = _dept_def(department_ontologies, "development", "regional_artist")
    cur_exh = _dept_def(department_ontologies, "curatorial", "exhibition_ready")
    cur_emg = _dept_def(department_ontologies, "curatorial", "emerging_artist")
    dev_gift = _dept_def(department_ontologies, "development", "restricted_gift")
    reg_gift = _dept_def(department_ontologies, "registrar", "restricted_gift")
    reg_prov = _dept_def(department_ontologies, "registrar", "provenance_verified")
    cur_prov = _dept_def(department_ontologies, "curatorial", "provenance_verified")
    con_care = _dept_def(department_ontologies, "conservation", "direct_care")
    reg_care = _dept_def(department_ontologies, "registrar", "direct_care")
    cur_core = _dept_def(department_ontologies, "curatorial", "core_collection")
    reg_core = _dept_def(department_ontologies, "registrar", "core_collection")

    quarters_out: list[QuarterMetrics] = []
    breach_first_q: dict[str, int] = {}
    breach_peak: dict[str, float] = {}

    for q in range(1, num_quarters + 1):
        # 1. Active quota after phase-in schedule
        if policy.quota_phase_in_quarters > 0:
            ramp = min(1.0, q / float(policy.quota_phase_in_quarters))
            effective_quota = initial.baseline_regional_share + ramp * (
                policy.regional_quota_pct - initial.baseline_regional_share
            )
        else:
            effective_quota = policy.regional_quota_pct

        # 2. Storage freeze check
        storage_util = storage_used / float(initial.storage_capacity_works)
        freeze_active = storage_util >= policy.storage_freeze_threshold_pct

        # 3. Acquisition & gift pipeline
        donor_factor = _clamp(donor_goodwill / 75.0, 0.30, 1.25)
        raw_gifts = initial.quarterly_gift_inflow * donor_factor

        # Gift rejection rate: combines lock-years cap, provenance strictness, and registrar/dev ontology
        lock_rejection = max(0.0, (3 - policy.max_gift_display_lock_years) * 0.08)
        prov_rejection = max(0.0, (policy.provenance_tier_strictness - 0.65) * 0.45)
        gift_ont_reject = 0.5 * (dev_gift.gift_rejection_delta + reg_gift.gift_rejection_delta)
        gift_drift_friction = 0.14 if drift_by_term.get("restricted_gift", 0) > 0 else 0.0
        prov_drift_friction = 0.10 if drift_by_term.get("provenance_verified", 0) > 0 else 0.0

        reject_rate = _clamp(
            0.08
            + lock_rejection
            + prov_rejection
            + gift_ont_reject
            + reg_prov.gift_rejection_delta * 0.5
            + gift_drift_friction
            + prov_drift_friction,
            0.02,
            0.85,
        )
        rejected_gifts = raw_gifts * reject_rate
        accepted_gifts = (raw_gifts - rejected_gifts) * (0.35 if freeze_active else 1.0)
        total_rejected_gifts += rejected_gifts

        # Purchases: constrained by regional market supply + budget + storage freeze
        supply_mult = cur_reg.supply_multiplier * cur_emg.supply_multiplier * reg_prov.supply_multiplier
        # Abrupt high quota with narrow supply creates quota-fulfillment friction & price premium
        quota_pressure = max(0.0, effective_quota - 0.35 * supply_mult)
        reg_drift = drift_by_term.get("regional_artist", 0) > 0

        cost_mult = cur_reg.cost_multiplier * cur_emg.cost_multiplier * cur_core.cost_multiplier
        cost_mult *= 1.0 + 0.45 * quota_pressure
        effective_acq_budget = initial.acquisition_budget_quarterly_k * (
            1.0 - policy.conservation_temp_staff_budget_pct
        )
        # Deaccession proceeds add to acquisitions (1 - direct_care_share) or direct care
        deacc_q = initial.annual_deaccession_proceeds_k / 4.0
        acq_from_deacc = deacc_q * (1.0 - policy.deaccession_direct_care_share)
        care_from_deacc = deacc_q * policy.deaccession_direct_care_share

        affordable_purchases = (effective_acq_budget + acq_from_deacc) / max(4.0, initial.avg_work_cost_k * cost_mult)
        desired_purchases = initial.quarterly_purchase_target * (0.25 if freeze_active else 1.0)
        # If regional_artist ontology drifts between Curatorial & Development, mid-pipeline holds cut throughput
        deadlock_penalty = 0.72 if (reg_drift and effective_quota >= 0.40) else 1.0
        purchases = min(desired_purchases, affordable_purchases * supply_mult) * deadlock_penalty

        acquired = accepted_gifts + purchases
        cumulative_acquired += acquired

        # True audited regional share (uses objective artist residence/birthplace, NOT donor_residence inflation!)
        if dev_reg.definition_id == "donor_residence" and cur_reg.definition_id != "donor_residence":
            # Development miscounts local-donor gifts as regional -> audited share falls short!
            achieved_reg_share = _clamp(
                initial.baseline_regional_share * 0.55 + effective_quota * 0.48 - 0.10,
                0.05,
                0.85,
            )
        elif dev_reg.definition_id == "donor_residence" and cur_reg.definition_id == "donor_residence":
            achieved_reg_share = _clamp(effective_quota * 0.52, 0.05, 0.75)
        else:
            fill_ratio = _clamp(supply_mult * (0.85 if reg_drift else 1.0), 0.55, 1.05)
            achieved_reg_share = _clamp(
                initial.baseline_regional_share * 0.20 + effective_quota * 0.85 * fill_ratio,
                0.05,
                0.90,
            )
        cumulative_regional += acquired * achieved_reg_share

        # 4. Conservation load & backlog dynamics
        # Curatorial selects works under cur_exh; Conservation gates under con_exh + policy.conservation_gate_hours
        exh_drift = drift_by_term.get("exhibition_ready", 0) > 0
        base_hours_per_work = 9.0 + cur_exh.treatment_hours_delta + cur_emg.treatment_hours_delta * 0.65
        # Policy conservation gate caps per-work hours ONLY when departments share the gate definition
        gate_effectiveness = 0.45 if exh_drift else 0.90
        capped_hours_per_work = base_hours_per_work - gate_effectiveness * max(
            0.0, base_hours_per_work - float(policy.conservation_gate_hours)
        )
        # If Curatorial uses aesthetically_complete while Conservation enforces <=5h, unexpected rework surges
        mismatch_rework_hours = (
            (acquired * 6.5)
            if (exh_drift and cur_exh.definition_id == "aesthetically_complete")
            else (acquired * 2.5 if exh_drift else 0.0)
        )
        incoming_hours = max(2.0, acquired * capped_hours_per_work + mismatch_rework_hours)

        # Conservation capacity boosted by temp-staff redirect + direct-care funding
        temp_staff_k = initial.acquisition_budget_quarterly_k * policy.conservation_temp_staff_budget_pct
        extra_hours_from_budget = (temp_staff_k + care_from_deacc) * 1.35
        care_bonus_hours = max(0.0, -con_care.treatment_hours_delta) * 4.5
        effective_capacity = initial.conservation_capacity_hours_per_q + extra_hours_from_budget + care_bonus_hours

        backlog_hrs = max(0.0, backlog_hrs + incoming_hours - effective_capacity)
        backlog_quarters = backlog_hrs / max(1.0, initial.conservation_capacity_hours_per_q)

        # 5. Storage utilization dynamics
        # Direct care storage upgrades + outgoing loans/deaccessions free space
        care_storage_relief = (
            initial.storage_capacity_works * con_care.storage_relief_delta * 0.35
            if policy.deaccession_direct_care_share >= 0.20
            else 0.0
        )
        core_storage_relief = (
            initial.storage_capacity_works
            * (0.5 * (cur_core.storage_relief_delta + reg_core.storage_relief_delta))
            * 0.30
        )
        natural_deacc_outflow = max(
            1.0, initial.annual_deaccession_proceeds_k / max(10.0, initial.avg_work_cost_k * 4.0)
        )
        storage_used = max(
            0.2 * initial.storage_capacity_works,
            storage_used + acquired - natural_deacc_outflow - care_storage_relief - core_storage_relief,
        )
        storage_util = storage_used / float(initial.storage_capacity_works)

        # 6. Donor goodwill dynamics (compounding!)
        # Rejecting gifts, strict display-lock bans, and Development-vs-Registrar conflict erode donor goodwill
        goodwill_drop = (
            (reject_rate - 0.16) * 24.0
            + (4.5 if gift_drift_friction > 0 else 0.0)
            + (3.0 if reg_drift else 0.0)
            + (2.5 if freeze_active else 0.0)
        )
        goodwill_recovery = 2.5 if (reject_rate <= 0.18 and policy.max_gift_display_lock_years >= 2) else 0.8
        donor_goodwill = _clamp(donor_goodwill - max(0.0, goodwill_drop) + goodwill_recovery, 5.0, 100.0)

        # 7. Unrestricted reserve / budget dynamics
        # Low donor goodwill shrinks annual giving; high backlog/storage adds emergency operating cost
        quarterly_ops_k = initial.annual_operating_budget_k / 4.0
        donor_rev_shortfall_k = max(0.0, (68.0 - donor_goodwill) / 68.0) * (quarterly_ops_k * 0.24)
        quota_overrun_k = max(0.0, (cost_mult - 1.15)) * (initial.acquisition_budget_quarterly_k * 0.45)
        emergency_care_k = max(0.0, backlog_quarters - 1.8) * (quarterly_ops_k * 0.09)
        storage_overflow_k = max(0.0, storage_util - 0.88) * (quarterly_ops_k * 0.35)
        # Healthy donor goodwill + moderate costs gently rebuild reserves
        reserve_inflow_k = quarterly_ops_k * (0.045 if donor_goodwill >= 62.0 else 0.015)

        reserve_k = max(
            0.0,
            reserve_k
            + reserve_inflow_k
            - donor_rev_shortfall_k
            - quota_overrun_k
            - emergency_care_k
            - storage_overflow_k,
        )
        reserve_ratio = reserve_k / max(1.0, initial.annual_operating_budget_k)

        # 8. Provenance & AAM accreditation audit risk dynamics
        prov_strict_effect = (0.60 - policy.provenance_tier_strictness) * 16.0
        ont_prov_delta = (
            0.5 * (reg_prov.provenance_risk_delta + cur_prov.provenance_risk_delta)
            + (
                0.5 * (con_care.provenance_risk_delta + reg_care.provenance_risk_delta)
                if policy.deaccession_direct_care_share > 0.05
                else 0.0
            )
            + (dev_reg.provenance_risk_delta if dev_reg.definition_id == "donor_residence" else 0.0)
        )
        # Drift on provenance_verified or direct_care creates compliance blind spots
        prov_drift_penalty = 5.0 if drift_by_term.get("provenance_verified", 0) > 0 else 0.0
        care_drift_penalty = (
            4.5 if (drift_by_term.get("direct_care", 0) > 0 and policy.deaccession_direct_care_share > 0.05) else 0.0
        )
        prov_risk = _clamp(
            prov_risk + 0.55 * (prov_strict_effect + ont_prov_delta) + prov_drift_penalty + care_drift_penalty - 1.5,
            5.0,
            100.0,
        )

        # 9. Exhibition rotation rate dynamics
        # Conservation backlog & permissive gift display locks choke gallery turnover
        backlog_drag = max(0.0, backlog_quarters - 1.4) * 0.11
        lock_drag = max(0.0, policy.max_gift_display_lock_years - 4) * 0.025
        ont_rot = 0.5 * (cur_core.rotation_delta + reg_core.rotation_delta) + 0.5 * (
            dev_gift.rotation_delta + reg_gift.rotation_delta
        )
        core_drift_drag = 0.04 if drift_by_term.get("core_collection", 0) > 0 else 0.0
        rotation_rate = _clamp(
            0.70 * rotation_rate
            + 0.30 * (initial.baseline_rotation_rate + ont_rot - backlog_drag - lock_drag - core_drift_drag),
            0.10,
            0.95,
        )

        # Count total ontology friction events this quarter
        friction_events = float(sum(drift_by_term.values())) * (
            1.2 + 0.3 * acquired / max(1.0, initial.quarterly_purchase_target)
        )

        # 10. Evaluate hard KPI breaches for quarter q
        q_breaches: list[str] = []
        severity_map: dict[str, float] = {}
        if reserve_ratio < THRESHOLDS["budget_starvation"]:
            q_breaches.append("budget_starvation")
            severity_map["budget_starvation"] = (THRESHOLDS["budget_starvation"] - reserve_ratio) / THRESHOLDS[
                "budget_starvation"
            ]
        if backlog_quarters > THRESHOLDS["conservation_bottleneck"]:
            q_breaches.append("conservation_bottleneck")
            severity_map["conservation_bottleneck"] = (
                backlog_quarters - THRESHOLDS["conservation_bottleneck"]
            ) / THRESHOLDS["conservation_bottleneck"]
        if storage_util > THRESHOLDS["storage_overflow"]:
            q_breaches.append("storage_overflow")
            severity_map["storage_overflow"] = (storage_util - THRESHOLDS["storage_overflow"]) / (
                1.0 - THRESHOLDS["storage_overflow"]
            )
        if donor_goodwill < THRESHOLDS["donor_flight"]:
            q_breaches.append("donor_flight")
            severity_map["donor_flight"] = (THRESHOLDS["donor_flight"] - donor_goodwill) / THRESHOLDS["donor_flight"]
        if prov_risk > THRESHOLDS["provenance_compliance_breach"]:
            q_breaches.append("provenance_compliance_breach")
            severity_map["provenance_compliance_breach"] = (prov_risk - THRESHOLDS["provenance_compliance_breach"]) / (
                100.0 - THRESHOLDS["provenance_compliance_breach"]
            )
        if rotation_rate < THRESHOLDS["gallery_stagnation"]:
            q_breaches.append("gallery_stagnation")
            severity_map["gallery_stagnation"] = (THRESHOLDS["gallery_stagnation"] - rotation_rate) / THRESHOLDS[
                "gallery_stagnation"
            ]

        for kpi in q_breaches:
            if kpi not in breach_first_q:
                breach_first_q[kpi] = q
            breach_peak[kpi] = max(breach_peak.get(kpi, 0.0), severity_map[kpi])

        quarters_out.append(
            QuarterMetrics(
                quarter=q,
                unrestricted_reserve_ratio=round(reserve_ratio, 4),
                conservation_backlog_quarters=round(backlog_quarters, 4),
                storage_utilization=round(storage_util, 4),
                donor_goodwill=round(donor_goodwill, 2),
                provenance_audit_risk=round(prov_risk, 2),
                exhibition_rotation_rate=round(rotation_rate, 4),
                regional_acquisition_share=round(achieved_reg_share, 4),
                acquired_works=round(acquired, 2),
                rejected_gifts=round(rejected_gifts, 2),
                ontology_friction_events=round(friction_events, 2),
                breached_kpis=tuple(q_breaches),
            )
        )

    breaches = tuple(
        BreachEvent(
            kpi=kpi,
            first_quarter=breach_first_q[kpi],
            peak_severity=round(breach_peak[kpi], 4),
        )
        for kpi in sorted(breach_first_q, key=lambda k: (breach_first_q[k], -breach_peak[k]))
    )
    first_breach_q = min(breach_first_q.values()) if breach_first_q else None

    # Determine primary causal mechanism deterministically
    overall_reg_share = cumulative_regional / max(1e-6, cumulative_acquired)
    summary_metrics = {
        "regional_share_q8": round(overall_reg_share, 4),
        "provenance_risk_max": round(max(qm.provenance_audit_risk for qm in quarters_out), 2),
        "rotation_rate_q8": round(quarters_out[-1].exhibition_rotation_rate, 4),
        "donor_retention_q8": round(quarters_out[-1].donor_goodwill, 2),
        "final_reserve_ratio": round(quarters_out[-1].unrestricted_reserve_ratio, 4),
        "peak_backlog_quarters": round(max(qm.conservation_backlog_quarters for qm in quarters_out), 4),
        "peak_storage_utilization": round(max(qm.storage_utilization for qm in quarters_out), 4),
        "total_rejected_gifts": round(total_rejected_gifts, 2),
    }
    objective_met = board_objective.is_met(summary_metrics)

    if not breaches:
        if not objective_met and drift_by_term.get("regional_artist", 0) > 0:
            primary_mechanism = "quota_definition_deadlock"
        else:
            primary_mechanism = "stable_operation"
    else:
        # Earliest breach breaks ties by peak severity; gallery_stagnation caused by backlog maps to conservation_bottleneck
        top = breaches[0]
        if top.kpi == "gallery_stagnation" and "conservation_bottleneck" in breach_first_q:
            primary_mechanism = "conservation_bottleneck"
        elif top.kpi == "budget_starvation" and drift_by_term.get("regional_artist", 0) > 0 and not objective_met:
            primary_mechanism = "quota_definition_deadlock"
        elif top.kpi == "gallery_stagnation":
            primary_mechanism = (
                "conservation_bottleneck" if summary_metrics["peak_backlog_quarters"] >= 1.8 else "donor_flight"
            )
        else:
            primary_mechanism = top.kpi

    return SimulationResult(
        quarters=tuple(quarters_out),
        breaches=breaches,
        first_breach_quarter=first_breach_q,
        primary_mechanism=primary_mechanism,
        summary_metrics=summary_metrics,
        board_objective_met=objective_met,
    )
