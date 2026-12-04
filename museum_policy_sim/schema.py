"""Typed dataclasses for museum policy simulation and ontology drift."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BREACH_KPIS: tuple[str, ...] = (
    "budget_starvation",
    "conservation_bottleneck",
    "storage_overflow",
    "donor_flight",
    "provenance_compliance_breach",
    "gallery_stagnation",
)

CAUSAL_MECHANISMS: tuple[str, ...] = (
    "conservation_bottleneck",
    "donor_flight",
    "budget_starvation",
    "storage_overflow",
    "provenance_compliance_breach",
    "quota_definition_deadlock",
    "stable_operation",
)


@dataclass(frozen=True)
class MuseumInitialState:
    """Starting operational snapshot at Q0 for a museum institution."""

    museum_name: str
    institution_type: str
    annual_operating_budget_k: float
    unrestricted_reserve_k: float
    acquisition_budget_quarterly_k: float
    conservation_capacity_hours_per_q: float
    conservation_backlog_hours: float
    storage_capacity_works: int
    storage_used_works: int
    active_donors: int
    donor_goodwill: float  # 0..100
    quarterly_gift_inflow: float
    quarterly_purchase_target: float
    baseline_regional_share: float  # 0..1
    baseline_rotation_rate: float  # 0..1
    baseline_provenance_risk: float  # 0..100
    annual_deaccession_proceeds_k: float
    avg_work_cost_k: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicySpec:
    """Structured representation of a proposed curation & acquisition policy."""

    regional_quota_pct: float  # 0.0..0.80
    quota_phase_in_quarters: int  # 0, 2, or 4
    max_gift_display_lock_years: int  # 0..10
    conservation_gate_hours: int  # 5..40
    conservation_temp_staff_budget_pct: float  # 0.0..0.25
    provenance_tier_strictness: float  # 0.2..1.0
    storage_freeze_threshold_pct: float  # 0.75..0.98
    deaccession_direct_care_share: float  # 0.0..0.60

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoardObjective:
    """Primary institutional goal that any patched policy must still preserve."""

    metric: str  # regional_share_q8 | provenance_risk_max | rotation_rate_q8 | donor_retention_q8
    direction: str  # "gte" or "lte"
    threshold: float
    description: str

    def is_met(self, summary: dict[str, float]) -> bool:
        val = summary[self.metric]
        if self.direction == "gte":
            return val >= self.threshold - 1e-6
        if self.direction == "lte":
            return val <= self.threshold + 1e-6
        raise ValueError(f"Unknown direction: {self.direction}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DepartmentLogEntry:
    """Operational case note or memo snippet implicitly revealing working definitions."""

    quarter_label: str
    department: str
    other_department: str | None
    case_id: str
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuarterMetrics:
    """End-of-quarter operational state produced by the simulator."""

    quarter: int
    unrestricted_reserve_ratio: float
    conservation_backlog_quarters: float
    storage_utilization: float
    donor_goodwill: float
    provenance_audit_risk: float
    exhibition_rotation_rate: float
    regional_acquisition_share: float
    acquired_works: float
    rejected_gifts: float
    ontology_friction_events: float
    breached_kpis: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["breached_kpis"] = list(self.breached_kpis)
        return d


@dataclass(frozen=True)
class BreachEvent:
    """First-occurrence summary for each KPI that breached during Q1..Q8."""

    kpi: str
    first_quarter: int
    peak_severity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationResult:
    """Complete 8-quarter rollout outcome."""

    quarters: tuple[QuarterMetrics, ...]
    breaches: tuple[BreachEvent, ...]
    first_breach_quarter: int | None
    primary_mechanism: str
    summary_metrics: dict[str, float]
    board_objective_met: bool

    @property
    def breached_kpi_set(self) -> set[str]:
        return {b.kpi for b in self.breaches}

    def to_dict(self) -> dict[str, Any]:
        return {
            "quarters": [q.to_dict() for q in self.quarters],
            "breaches": [b.to_dict() for b in self.breaches],
            "first_breach_quarter": self.first_breach_quarter,
            "primary_mechanism": self.primary_mechanism,
            "summary_metrics": dict(self.summary_metrics),
            "board_objective_met": self.board_objective_met,
        }


@dataclass(frozen=True)
class PolicyPatch:
    """Targeted canonical definitions + policy lever adjustments proposed by a model."""

    canonical_definitions: dict[str, str] = field(default_factory=dict)
    policy_overrides: dict[str, float | int] = field(default_factory=dict)
    rationale: str = ""

    def edit_count(self) -> int:
        return len(self.canonical_definitions) + len(self.policy_overrides)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PolicyScenario:
    """A full museum (or transfer-domain) policy + ontology-drift evaluation instance."""

    scenario_id: str
    split: str  # train | val | test_id | test_ood
    domain: str  # museum | university_grants | civic_archive
    seed: int
    initial_state: MuseumInitialState
    proposed_policy: PolicySpec
    board_objective: BoardObjective
    active_terms: tuple[str, ...]
    department_ontologies: dict[str, dict[str, str]]  # dept -> {term -> def_id}
    policy_memo: str
    department_logs: tuple[DepartmentLogEntry, ...]
    ground_truth_sim: SimulationResult
    reference_patch: PolicyPatch | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "split": self.split,
            "domain": self.domain,
            "seed": self.seed,
            "initial_state": self.initial_state.to_dict(),
            "proposed_policy": self.proposed_policy.to_dict(),
            "board_objective": self.board_objective.to_dict(),
            "active_terms": list(self.active_terms),
            "department_ontologies": {
                dept: dict(mapping) for dept, mapping in self.department_ontologies.items()
            },
            "policy_memo": self.policy_memo,
            "department_logs": [entry.to_dict() for entry in self.department_logs],
            "ground_truth_sim": self.ground_truth_sim.to_dict(),
            "reference_patch": self.reference_patch.to_dict() if self.reference_patch else None,
        }
