"""Public purchasing: a transfer domain, never trained on. Candidates are vendor bids."""

from __future__ import annotations

import random

from slate_audit.domain import Domain, FieldSpec, GuardSpec, LimitSpec, Reading, Term
from slate_audit.predicates import Cond, Record

_CATEGORIES = ("office supplies", "janitorial", "catering", "landscaping", "IT hardware", "printing")


def _sample_bid(rng: random.Random) -> Record:
    return {
        "category": rng.choice(_CATEGORIES),
        "bid_k": rng.choice((6, 10, 14, 20, 26, 34, 45, 60, 80, 120)),
        "hq_in_county": rng.random() < 0.45,
        "local_staff_pct": rng.choice((0, 10, 20, 35, 50, 60, 75, 90, 100)),
        "years_in_county": rng.choice((0, 0, 1, 2, 4, 5, 7, 10, 15, 25)),
        "employees": rng.choice((4, 9, 18, 30, 45, 60, 85, 150, 400)),
        "revenue_m": rng.choice((1, 2, 3, 4, 6, 9, 15, 40)),
        "sb_certified": rng.random() < 0.45,
        "eco_label": rng.random() < 0.45,
        "recycled_pct": rng.choice((0, 10, 20, 30, 40, 60, 80)),
        "ship_miles": rng.choice((10, 40, 80, 120, 250, 600, 1500)),
        "onboarding_hours": rng.choice((0, 2, 4, 6, 8, 12, 16, 24)),
        "incumbent": rng.random() < 0.4,
    }


_LOCAL = Term(
    term_id="local_supplier",
    display="local supplier",
    requirement="comes from a local supplier",
    teams=("purchasing", "finance", "operations"),
    readings=(
        Reading(
            reading_id="county_headquarters",
            rule="A bid qualifies when the vendor is headquartered in the county.",
            purpose="keep contract dollars with firms based in the county",
            test=Cond("hq_in_county", "eq", True),
            cleared_notes=("Their home office is here.", "A county firm."),
            declined_notes=("Head office is elsewhere.", "Run from outside the county."),
        ),
        Reading(
            reading_id="county_workforce",
            rule="A bid qualifies when at least 50% of the vendor's employees work in the county.",
            purpose="support jobs held by people who work in the county",
            test=Cond("local_staff_pct", "ge", 50),
            cleared_notes=("Most of the payroll is local.", "The jobs are here."),
            declined_notes=("Most of the staff sit elsewhere.", "Few local jobs behind this bid."),
        ),
        Reading(
            reading_id="county_tenure",
            rule="A bid qualifies when the vendor has operated in the county for at least 5 years.",
            purpose="reward firms with a long operating history in the county",
            test=Cond("years_in_county", "ge", 5),
            cleared_notes=("Has done business here for years.", "A long-standing presence."),
            declined_notes=("Too new to the county.", "Only recently set up here."),
        ),
    ),
)

_SMALL = Term(
    term_id="small_business",
    display="small business",
    requirement="comes from a small business",
    teams=("purchasing", "finance", "compliance"),
    readings=(
        Reading(
            reading_id="small_headcount",
            rule="A bid qualifies when the vendor has fewer than 50 employees.",
            purpose="open contracts to firms with small workforces",
            test=Cond("employees", "lt", 50),
            cleared_notes=("A small crew.", "Small headcount."),
            declined_notes=("Too many people on staff.", "Headcount is past small."),
        ),
        Reading(
            reading_id="small_revenue",
            rule="A bid qualifies when the vendor's annual revenue is under $5M.",
            purpose="direct spending to firms with modest sales",
            test=Cond("revenue_m", "lt", 5),
            cleared_notes=("Modest sales.", "Small by revenue."),
            declined_notes=("Revenue is too large.", "Sales are beyond small."),
        ),
        Reading(
            reading_id="state_certified",
            rule="A bid qualifies when the vendor holds the state small-business certification.",
            purpose="rely on the state's certification so that eligibility can be audited",
            test=Cond("sb_certified", "eq", True),
            cleared_notes=("Certificate is on file.", "The state has certified them."),
            declined_notes=("No certificate on file.", "Not certified by the state."),
        ),
    ),
)

_SUSTAINABLE = Term(
    term_id="sustainable_product",
    display="sustainable product",
    requirement="is for a sustainable product",
    teams=("sustainability", "purchasing", "operations"),
    readings=(
        Reading(
            reading_id="eco_label",
            rule="A bid qualifies when the product carries a recognized eco-label.",
            purpose="buy products whose claims a third party has certified",
            test=Cond("eco_label", "eq", True),
            cleared_notes=("Carries the label.", "Third-party certified."),
            declined_notes=("No label.", "Nobody independent has certified it."),
        ),
        Reading(
            reading_id="recycled_content",
            rule="A bid qualifies when the product has at least 30% recycled content.",
            purpose="raise the recycled content of what the agency buys",
            test=Cond("recycled_pct", "ge", 30),
            cleared_notes=("Enough recycled material.", "Recycled content is high enough."),
            declined_notes=("Too little recycled material.", "Mostly virgin material."),
        ),
        Reading(
            reading_id="short_haul",
            rule="A bid qualifies when the product ships from within 100 miles.",
            purpose="cut the freight emissions of deliveries",
            test=Cond("ship_miles", "le", 100),
            cleared_notes=("Short haul.", "Ships from nearby."),
            declined_notes=("Comes from too far away.", "A long freight leg."),
        ),
    ),
)

PROCUREMENT = Domain(
    domain_id="procurement",
    item="bid",
    items="bids",
    selected="awarded",
    id_prefix="B",
    clauses=(
        "This cycle the agency awards a bid only if it {requirements}.",
        "A bid may be awarded this cycle only if it {requirements}.",
    ),
    fields=(
        FieldSpec("category", "category"),
        FieldSpec("bid_k", "bid", prefix="$", unit="k"),
        FieldSpec("hq_in_county", "headquartered in county"),
        FieldSpec("local_staff_pct", "employees working in county", unit="%"),
        FieldSpec("years_in_county", "years operating in county"),
        FieldSpec("employees", "employees"),
        FieldSpec("revenue_m", "annual revenue", prefix="$", unit="M"),
        FieldSpec("sb_certified", "state small-business certified"),
        FieldSpec("eco_label", "eco-label"),
        FieldSpec("recycled_pct", "recycled content", unit="%"),
        FieldSpec("ship_miles", "ships from", unit=" mi"),
        FieldSpec("onboarding_hours", "onboarding hours needed"),
        FieldSpec("incumbent", "current vendor"),
    ),
    terms=(_LOCAL, _SMALL, _SUSTAINABLE),
    capacities=(
        LimitSpec(limit_id="budget", kind="sum", text="The contract budget for this cycle is ${cap}k.", field="bid_k"),
        LimitSpec(
            limit_id="onboarding",
            kind="sum",
            text="Vendor onboarding has {cap} staff hours for the bids awarded this cycle.",
            field="onboarding_hours",
        ),
        LimitSpec(limit_id="receiving", kind="count", text="Receiving can handle {cap} awarded bids."),
    ),
    commitments=(
        LimitSpec(
            limit_id="continuity",
            kind="declined",
            text="No more than {cap} of the bids from current vendors may go unawarded this cycle.",
            scope=Cond("incumbent", "eq", True),
        ),
        LimitSpec(
            limit_id="expiring_services",
            kind="floor",
            text=(
                "At least {cap} of the bids awarded must be for janitorial or catering, "
                "where contracts end this cycle."
            ),
            scope=Cond("category", "in", ("janitorial", "catering")),
        ),
        LimitSpec(
            limit_id="security_review",
            kind="ceiling",
            text="No more than {cap} of the bids awarded may be for IT hardware, which security must review.",
            scope=Cond("category", "eq", "IT hardware"),
        ),
    ),
    guards=(
        GuardSpec(guard_id="bid_ceiling", text="Reject any bid above ${cap}k.", field="bid_k"),
        GuardSpec(
            guard_id="onboarding_ceiling",
            text="Reject any bid that needs more than {cap} onboarding hours.",
            field="onboarding_hours",
        ),
    ),
    institutions_train=(),
    institutions_eval=(
        "the City of Marlow purchasing office",
        "Tarrant Ridge County general services",
        "the Port of Eastgate",
        "Lindqvist Unified School District",
    ),
    sample_record=_sample_bid,
)
