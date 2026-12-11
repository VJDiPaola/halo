"""Formal departmental ontology catalog and semantic-drift detection primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEPARTMENTS: tuple[str, ...] = (
    "curatorial",
    "conservation",
    "development",
    "registrar",
)


@dataclass(frozen=True)
class TermDefinition:
    """One concrete departmental interpretation of an institutional policy term."""

    definition_id: str
    label: str
    operational_rule: str
    # Quantitative operational effects applied when a department uses this definition
    supply_multiplier: float = 1.0
    treatment_hours_delta: float = 0.0
    cost_multiplier: float = 1.0
    gift_rejection_delta: float = 0.0
    provenance_risk_delta: float = 0.0
    rotation_delta: float = 0.0
    storage_relief_delta: float = 0.0
    regional_credit_inflation: float = 0.0


@dataclass(frozen=True)
class PolicyTermSpec:
    """A policy term with competing operational definitions across museum departments."""

    term_id: str
    display_name: str
    relevant_departments: tuple[str, ...]
    definitions: dict[str, TermDefinition]
    recommended_canonical: str


ONTOLOGY_CATALOG: dict[str, PolicyTermSpec] = {
    "regional_artist": PolicyTermSpec(
        term_id="regional_artist",
        display_name="Regional Artist",
        relevant_departments=("curatorial", "development"),
        recommended_canonical="artist_current_residence",
        definitions={
            "artist_birthplace": TermDefinition(
                definition_id="artist_birthplace",
                label="Born within the museum's tri-state region",
                operational_rule="Only artists born in the 3-state catchment count toward the regional quota.",
                supply_multiplier=0.65,
                cost_multiplier=1.18,
            ),
            "artist_current_residence": TermDefinition(
                definition_id="artist_current_residence",
                label="Residing or maintaining a studio in the region for >= 3 years",
                operational_rule="Artists currently living or working in the region for 3+ years qualify.",
                supply_multiplier=1.0,
                cost_multiplier=1.0,
            ),
            "donor_residence": TermDefinition(
                definition_id="donor_residence",
                label="Work gifted or funded by a local/regional donor",
                operational_rule="Development counts any gift from a local patron as regional regardless of artist origin.",
                supply_multiplier=1.20,
                regional_credit_inflation=0.22,
                provenance_risk_delta=2.5,
            ),
        },
    ),
    "exhibition_ready": PolicyTermSpec(
        term_id="exhibition_ready",
        display_name="Exhibition-Ready",
        relevant_departments=("curatorial", "conservation", "registrar"),
        recommended_canonical="treatment_under_5h_and_framed",
        definitions={
            "aesthetically_complete": TermDefinition(
                definition_id="aesthetically_complete",
                label="Artist-finished and visually suitable for gallery display",
                operational_rule="Curators approve any finished work without pre-assessing structural conservation hours.",
                treatment_hours_delta=13.0,
                rotation_delta=0.02,
            ),
            "treatment_under_5h_and_framed": TermDefinition(
                definition_id="treatment_under_5h_and_framed",
                label="Requires <= 5 conservation hours with climate-safe mount/framing",
                operational_rule="Conservation requires <= 5h stabilization and archival housing before accession.",
                supply_multiplier=0.88,
                treatment_hours_delta=-3.0,
                rotation_delta=0.03,
            ),
            "cataloged_and_rights_cleared": TermDefinition(
                definition_id="cataloged_and_rights_cleared",
                label="Registrar-cataloged with copyright and loan rights cleared",
                operational_rule="Registrar focuses on rights/insurance paperwork and skips physical fragility screening.",
                treatment_hours_delta=6.5,
                provenance_risk_delta=-2.0,
            ),
        },
    ),
    "emerging_artist": PolicyTermSpec(
        term_id="emerging_artist",
        display_name="Emerging Artist",
        relevant_departments=("curatorial", "conservation", "development"),
        recommended_canonical="career_under_10y",
        definitions={
            "career_under_10y": TermDefinition(
                definition_id="career_under_10y",
                label="Active exhibition career under 10 years",
                operational_rule="Artists within 10 years of their first juried group show.",
                supply_multiplier=1.0,
                cost_multiplier=0.92,
                treatment_hours_delta=1.5,
            ),
            "no_major_museum_solo": TermDefinition(
                definition_id="no_major_museum_solo",
                label="No prior solo exhibition at an accredited museum",
                operational_rule="Includes established commercial/mid-career artists priced well above emerging budgets.",
                supply_multiplier=1.10,
                cost_multiplier=1.42,
            ),
            "auction_under_25k": TermDefinition(
                definition_id="auction_under_25k",
                label="Primary or secondary market value under $25k",
                operational_rule="Prioritizes low-cost experimental media with higher conservation fragility and lower donor appeal.",
                supply_multiplier=1.15,
                cost_multiplier=0.72,
                treatment_hours_delta=9.5,
                gift_rejection_delta=0.06,
            ),
        },
    ),
    "restricted_gift": PolicyTermSpec(
        term_id="restricted_gift",
        display_name="Restricted Gift",
        relevant_departments=("development", "registrar", "curatorial"),
        recommended_canonical="binding_legal_covenant_only",
        definitions={
            "any_display_or_naming_clause": TermDefinition(
                definition_id="any_display_or_naming_clause",
                label="Any donor preference on credit line, gallery placement, or display frequency",
                operational_rule="Flags standard courtesy naming/loan requests as prohibited restrictions and rejects gifts.",
                gift_rejection_delta=0.38,
                rotation_delta=0.04,
            ),
            "binding_legal_covenant_only": TermDefinition(
                definition_id="binding_legal_covenant_only",
                label="Legally enforceable deed restriction binding display or deaccession",
                operational_rule="Allows courtesy credit lines while rejecting binding multi-year display mandates.",
                gift_rejection_delta=0.08,
                rotation_delta=0.02,
            ),
            "permanent_non_deaccession_only": TermDefinition(
                definition_id="permanent_non_deaccession_only",
                label="Only clauses banning deaccession in perpetuity",
                operational_rule="Accepts multi-year exhibition promises that lock up gallery walls and reduce rotation.",
                gift_rejection_delta=-0.04,
                rotation_delta=-0.10,
            ),
        },
    ),
    "provenance_verified": PolicyTermSpec(
        term_id="provenance_verified",
        display_name="Provenance-Verified",
        relevant_departments=("registrar", "curatorial", "development"),
        recommended_canonical="clean_registry_since_1998",
        definitions={
            "continuous_since_1970": TermDefinition(
                definition_id="continuous_since_1970",
                label="Unbroken documentary chain of ownership since Nov 1970 (UNESCO)",
                operational_rule="Rejects legacy gifts or acquisitions lacking unbroken 1970 paper trails.",
                supply_multiplier=0.68,
                gift_rejection_delta=0.30,
                provenance_risk_delta=-8.0,
            ),
            "clean_registry_since_1998": TermDefinition(
                definition_id="clean_registry_since_1998",
                label="Verified registry check + published provenance gap review (tiered)",
                operational_rule="Applies strict 1970 rules to antiquities/high-risk works and tiered registry checks elsewhere.",
                supply_multiplier=0.94,
                gift_rejection_delta=0.06,
                provenance_risk_delta=-3.5,
            ),
            "dealer_affidavit_sufficient": TermDefinition(
                definition_id="dealer_affidavit_sufficient",
                label="Signed dealer or donor good-faith title affidavit",
                operational_rule="Accepts gallery/donor sign-off without independent archival verification.",
                supply_multiplier=1.10,
                gift_rejection_delta=-0.05,
                provenance_risk_delta=12.5,
            ),
        },
    ),
    "direct_care": PolicyTermSpec(
        term_id="direct_care",
        display_name="Direct Care of Collections",
        relevant_departments=("conservation", "registrar", "development"),
        recommended_canonical="conservation_and_climate_storage",
        definitions={
            "hands_on_conservation_only": TermDefinition(
                definition_id="hands_on_conservation_only",
                label="Laboratory treatment and conservation materials only",
                operational_rule="Restricts deaccession care funds to bench treatment; prohibits vault/storage upgrades.",
                treatment_hours_delta=-4.0,
                storage_relief_delta=0.0,
                provenance_risk_delta=-1.5,
            ),
            "conservation_and_climate_storage": TermDefinition(
                definition_id="conservation_and_climate_storage",
                label="Conservation treatment plus climate-controlled storage/housing upgrades",
                operational_rule="Modern AAM-aligned direct care supporting both lab throughput and vault capacity.",
                treatment_hours_delta=-3.0,
                storage_relief_delta=0.05,
                provenance_risk_delta=-1.0,
            ),
            "all_collections_operations": TermDefinition(
                definition_id="all_collections_operations",
                label="General curatorial salaries, gallery lighting, and general overhead",
                operational_rule="Uses deaccession proceeds for general operations, triggering AAM accreditation sanctions.",
                provenance_risk_delta=14.0,
                storage_relief_delta=0.02,
            ),
        },
    ),
    "core_collection": PolicyTermSpec(
        term_id="core_collection",
        display_name="Core Collection",
        relevant_departments=("curatorial", "registrar"),
        recommended_canonical="accession_plus_long_term_loan",
        definitions={
            "permanent_accession_only": TermDefinition(
                definition_id="permanent_accession_only",
                label="Strictly owned permanent accessions (excludes long-term loans)",
                operational_rule="Limits rotation counts and deaccession candidates to permanently owned objects.",
                rotation_delta=-0.06,
                storage_relief_delta=-0.02,
            ),
            "accession_plus_long_term_loan": TermDefinition(
                definition_id="accession_plus_long_term_loan",
                label="Permanent accessions plus renewable multi-year institutional loans",
                operational_rule="Supports balanced gallery turnover and outgoing loan reciprocity.",
                rotation_delta=0.04,
                storage_relief_delta=0.03,
            ),
            "insured_value_over_50k": TermDefinition(
                definition_id="insured_value_over_50k",
                label="Works with insured valuation >= $50,000",
                operational_rule="Focuses exhibition and care priority on blue-chip works, starving emerging rotation.",
                rotation_delta=-0.08,
                cost_multiplier=1.22,
                regional_credit_inflation=-0.08,
            ),
        },
    ),
}


@dataclass(frozen=True)
class OntologyDriftPair:
    """A concrete semantic mismatch between two departments on one active policy term."""

    term: str
    dept_a: str
    dept_b: str
    def_a: str
    def_b: str

    def canonical_key(self) -> tuple[str, str, str]:
        a, b = sorted((self.dept_a, self.dept_b))
        return (self.term, a, b)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_ontology_drifts(
    department_ontologies: dict[str, dict[str, str]],
    active_terms: tuple[str, ...] | list[str],
) -> list[OntologyDriftPair]:
    """Return every unique (term, dept_a, dept_b) pair whose working definitions diverge."""
    drifts: list[OntologyDriftPair] = []
    for term in active_terms:
        spec = ONTOLOGY_CATALOG[term]
        depts = [
            d for d in spec.relevant_departments if d in department_ontologies and term in department_ontologies[d]
        ]
        for i in range(len(depts)):
            for j in range(i + 1, len(depts)):
                da, db = depts[i], depts[j]
                va = department_ontologies[da][term]
                vb = department_ontologies[db][term]
                if va != vb:
                    a_sorted, b_sorted = sorted((da, db))
                    drifts.append(
                        OntologyDriftPair(
                            term=term,
                            dept_a=a_sorted,
                            dept_b=b_sorted,
                            def_a=department_ontologies[a_sorted][term],
                            def_b=department_ontologies[b_sorted][term],
                        )
                    )
    return drifts


def validate_canonical_definition(term: str, definition_id: str) -> bool:
    """Return True if term and definition_id exist in ONTOLOGY_CATALOG."""
    spec = ONTOLOGY_CATALOG.get(term)
    if spec is None:
        return False
    return definition_id in spec.definitions
