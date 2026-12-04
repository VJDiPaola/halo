"""Foundation grantmaking: a transfer domain, never trained on. Candidates are grant applications."""

from __future__ import annotations

import random

from slate_audit.domain import Domain, FieldSpec, GuardSpec, LimitSpec, Reading, Term
from slate_audit.predicates import Cond, Record

_FOCUS = ("arts education", "food access", "youth sports", "housing counseling", "workforce training", "public health")


def _sample_application(rng: random.Random) -> Record:
    return {
        "focus": rng.choice(_FOCUS),
        "request_k": rng.choice((10, 15, 25, 30, 40, 50, 65, 80, 100, 150)),
        "years_since_training": rng.choice((1, 2, 3, 5, 6, 7, 8, 10, 14, 20)),
        "major_awards": rng.choice((0, 0, 0, 1, 2, 3)),
        "permanent_post": rng.random() < 0.4,
        "hq_in_district": rng.random() < 0.5,
        "board_resident_pct": rng.choice((10, 25, 40, 51, 60, 75, 90)),
        "served_resident_pct": rng.choice((20, 40, 55, 60, 70, 85, 95)),
        "match_letter": rng.random() < 0.55,
        "match_committed_pct": rng.choice((0, 10, 25, 50, 60, 80, 100)),
        "match_received": rng.random() < 0.4,
        "diligence_hours": rng.choice((2, 3, 4, 6, 8, 10, 14)),
        "returning": rng.random() < 0.4,
    }


_EARLY_CAREER = Term(
    term_id="early_career_lead",
    display="early-career project lead",
    requirement="has an early-career project lead",
    teams=("program", "panel", "compliance"),
    readings=(
        Reading(
            reading_id="recent_training",
            rule="An application qualifies when its project lead finished training no more than 7 years ago.",
            purpose="back people in the first years after their training",
            test=Cond("years_since_training", "le", 7),
            cleared_notes=("Recently out of training.", "Still new to the field."),
            declined_notes=("Too many years out.", "Finished training long ago."),
        ),
        Reading(
            reading_id="no_major_award",
            rule="An application qualifies when its project lead has never received a major award.",
            purpose="reach people the large funders have not yet backed",
            test=Cond("major_awards", "eq", 0),
            cleared_notes=("No major funding yet.", "Not yet picked up by the large funders."),
            declined_notes=("Already backed by major funders.", "Has major awards behind them."),
        ),
        Reading(
            reading_id="no_permanent_post",
            rule="An application qualifies when its project lead does not hold a permanent post.",
            purpose="support people who do not yet have a secure position",
            test=Cond("permanent_post", "eq", False),
            cleared_notes=("No permanent post yet.", "Still on a temporary contract."),
            declined_notes=("Holds a permanent post.", "Already has job security."),
        ),
    ),
)

_COMMUNITY = Term(
    term_id="community_based",
    display="community-based organization",
    requirement="comes from a community-based organization",
    teams=("program", "panel", "finance"),
    readings=(
        Reading(
            reading_id="district_office",
            rule="An application qualifies when the organization is headquartered in the district.",
            purpose="fund organizations that are based in the district",
            test=Cond("hq_in_district", "eq", True),
            cleared_notes=("Based in the district.", "Their office is here."),
            declined_notes=("Based outside the district.", "Run from elsewhere."),
        ),
        Reading(
            reading_id="resident_board",
            rule="An application qualifies when district residents hold at least 51% of the applicant's board seats.",
            purpose="fund organizations that district residents govern",
            test=Cond("board_resident_pct", "ge", 51),
            cleared_notes=("Residents hold the board.", "Governed by people who live here."),
            declined_notes=("The board is mostly outsiders.", "Residents do not control it."),
        ),
        Reading(
            reading_id="resident_clients",
            rule="An application qualifies when at least 60% of the people the applicant serves live in the district.",
            purpose="fund organizations whose services reach district residents",
            test=Cond("served_resident_pct", "ge", 60),
            cleared_notes=("Mostly serves residents.", "The clients are from here."),
            declined_notes=("Mostly serves people from elsewhere.", "Few residents among its clients."),
        ),
    ),
)

_MATCH = Term(
    term_id="match_secured",
    display="secured matching funds",
    requirement="has secured matching funds",
    teams=("finance", "program", "compliance"),
    readings=(
        Reading(
            reading_id="letter_on_file",
            rule="An application qualifies when a match commitment letter is on file.",
            purpose="see a written pledge from another funder before committing",
            test=Cond("match_letter", "eq", True),
            cleared_notes=("The letter is on file.", "Another funder has put it in writing."),
            declined_notes=("No letter on file.", "Nothing in writing from a co-funder."),
        ),
        Reading(
            reading_id="half_committed",
            rule="An application qualifies when at least 50% of the requested amount is committed as match.",
            purpose="make sure other funders carry at least half the cost",
            test=Cond("match_committed_pct", "ge", 50),
            cleared_notes=("At least half is matched.", "Co-funders carry enough of it."),
            declined_notes=("Less than half is matched.", "The match is too thin."),
        ),
        Reading(
            reading_id="money_received",
            rule="An application qualifies when the match money has already been received.",
            purpose="count only match money that has already arrived",
            test=Cond("match_received", "eq", True),
            cleared_notes=("The money has landed.", "The match is in the account."),
            declined_notes=("The money has not arrived.", "Still only a promise."),
        ),
    ),
)

GRANTS = Domain(
    domain_id="grants",
    item="application",
    items="applications",
    selected="funded",
    id_prefix="A",
    clauses=(
        "This round the foundation funds an application only if it {requirements}.",
        "An application may be funded this round only if it {requirements}.",
    ),
    fields=(
        FieldSpec("focus", "focus"),
        FieldSpec("request_k", "request", prefix="$", unit="k"),
        FieldSpec("years_since_training", "lead's years since training"),
        FieldSpec("major_awards", "lead's major awards"),
        FieldSpec("permanent_post", "lead holds a permanent post"),
        FieldSpec("hq_in_district", "headquartered in district"),
        FieldSpec("board_resident_pct", "board seats held by residents", unit="%"),
        FieldSpec("served_resident_pct", "clients who are residents", unit="%"),
        FieldSpec("match_letter", "match letter on file"),
        FieldSpec("match_committed_pct", "match committed", unit="%"),
        FieldSpec("match_received", "match money received"),
        FieldSpec("diligence_hours", "due-diligence hours needed"),
        FieldSpec("returning", "returning grantee"),
    ),
    terms=(_EARLY_CAREER, _COMMUNITY, _MATCH),
    capacities=(
        LimitSpec(limit_id="budget", kind="sum", text="The grant budget this round is ${cap}k.", field="request_k"),
        LimitSpec(
            limit_id="diligence",
            kind="sum",
            text="Staff have {cap} due-diligence hours for the applications funded this round.",
            field="diligence_hours",
        ),
        LimitSpec(limit_id="portfolio", kind="count", text="Program staff can manage {cap} new grants."),
    ),
    commitments=(
        LimitSpec(
            limit_id="grantee_relations",
            kind="declined",
            text="No more than {cap} of the applications from returning grantees may go unfunded this round.",
            scope=Cond("returning", "eq", True),
        ),
        LimitSpec(
            limit_id="county_partnership",
            kind="floor",
            text="At least {cap} of the applications funded must be in food access or public health.",
            scope=Cond("focus", "in", ("food access", "public health")),
        ),
        LimitSpec(
            limit_id="sports_share",
            kind="ceiling",
            text="No more than {cap} of the applications funded may be in youth sports.",
            scope=Cond("focus", "eq", "youth sports"),
        ),
    ),
    guards=(
        GuardSpec(guard_id="request_ceiling", text="Decline any request above ${cap}k.", field="request_k"),
        GuardSpec(
            guard_id="diligence_ceiling",
            text="Decline any application that needs more than {cap} due-diligence hours.",
            field="diligence_hours",
        ),
    ),
    institutions_train=(),
    institutions_eval=(
        "the Alder Street Foundation",
        "the Kessel Family Fund",
        "the Northbank Community Trust",
        "the Varga Foundation",
    ),
    sample_record=_sample_application,
)
