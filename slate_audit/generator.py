"""Seeded scenario generation. A split owns a seed range no other split touches, so no scenario is shared."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from slate_audit.audit import measure, solve
from slate_audit.domain import Domain, Term
from slate_audit.domains import DOMAINS
from slate_audit.predicates import Record
from slate_audit.scenario import Guard, Limit, Precedent, Scenario

SEEDS_PER_SPLIT = 100_000
# Terms a domain keeps out of `seen` splits: they appear only where a split asks for `held_out`.
HELD_OUT_TERMS = {"museum": ("provenance_verified",)}
ALIGNED_SHARE = 0.25
NOTE_RATE = 0.5
MAX_ATTEMPTS = 2_000


@dataclass(frozen=True)
class SplitSpec:
    """Which domains, terms, institution names and seeds a split draws from."""

    name: str
    domains: tuple[str, ...]
    first_seed: int
    terms: Literal["seen", "held_out", "all"]
    institutions: Literal["train", "eval"]


SPLITS = {
    spec.name: spec
    for spec in (
        SplitSpec("train", ("museum",), 100_000, "seen", "train"),
        SplitSpec("val", ("museum",), 200_000, "seen", "train"),
        SplitSpec("test_id", ("museum",), 300_000, "seen", "eval"),
        SplitSpec("test_term", ("museum",), 400_000, "held_out", "eval"),
        SplitSpec("test_ood", ("procurement", "grants"), 500_000, "all", "eval"),
    )
}


def split_terms(domain: Domain, spec: SplitSpec) -> tuple[Term, ...]:
    """The terms of `domain` that a split may draw."""
    held_out = HELD_OUT_TERMS.get(domain.domain_id, ())
    if spec.terms == "all":
        return domain.terms
    wanted = spec.terms == "held_out"
    return tuple(term for term in domain.terms if (term.term_id in held_out) == wanted)


def _precedents(
    rng: random.Random, domain: Domain, term: Term, reading_id: str, first_number: int
) -> tuple[Precedent, ...] | None:
    """Past decisions under one reading that no other reading of the term could have produced, or None."""
    own = term.reading(reading_id)
    others = [reading for reading in term.readings if reading.reading_id != reading_id]
    count = rng.choice((3, 4, 4, 5))
    for _ in range(60):
        records = [domain.sample_record(rng) for _ in range(count)]
        decisions = [own.test.holds(record) for record in records]
        told_apart = all(
            any(other.test.holds(record) != decision for record, decision in zip(records, decisions, strict=True))
            for other in others
        )
        if told_apart and len(set(decisions)) == 2:
            break
    else:
        return None
    precedents = []
    for offset, (record, decision) in enumerate(zip(records, decisions, strict=True)):
        notes = own.cleared_notes if decision else own.declined_notes
        note = rng.choice(notes) if rng.random() < NOTE_RATE else ""
        precedents.append(Precedent(f"P{first_number + offset}", record, decision, note))
    return tuple(precedents)


def _limits(
    rng: random.Random, domain: Domain, slate: tuple[tuple[str, Record], ...], intended: frozenset[str], minimum: int
) -> tuple[Limit, ...]:
    """Two or three limits, each capped near what selecting exactly the intended set would use."""
    usable = [spec for spec in domain.limits if spec.kind != "sum" or measure(spec, slate, intended) > 0]
    picked = rng.sample(usable, k=min(len(usable), rng.choice((2, 3))))
    limits = []
    for spec in domain.limits:
        if spec not in picked:
            continue
        base = measure(spec, slate, intended)
        if spec.kind == "sum":
            cap = max(1, round(base * rng.uniform(0.6, 1.3)))
        elif spec.kind == "count":
            cap = max(minimum, base + rng.choice((-2, -1, 0, 1, 2)))
        else:
            cap = base + rng.choice((0, 0, 1, 2))
        limits.append(Limit(f"L{len(limits) + 1}", spec.limit_id, cap))
    return tuple(limits)


def _guards(rng: random.Random, domain: Domain, slate: tuple[tuple[str, Record], ...]) -> tuple[Guard, ...] | None:
    """Each safeguard of the domain with a cap that drops some, and not all, of the slate records it covers."""
    guards = []
    for spec in domain.guards:
        values = sorted(
            {record[spec.field] for _, record in slate if spec.scope is None or spec.scope.holds(record)}
        )
        if len(values) < 2:
            return None
        cap = values[min(len(values) - 2, int(len(values) * rng.uniform(0.35, 0.75)))]
        guards.append(Guard(f"G{len(guards) + 1}", spec.guard_id, cap))
    return tuple(guards)


def _attempt(
    rng: random.Random, domain: Domain, term: Term, spec: SplitSpec, scenario_id: str, seed: int
) -> Scenario | None:
    reading_order = tuple(rng.sample([reading.reading_id for reading in term.readings], k=len(term.readings)))
    purpose_reading = rng.choice(reading_order)
    teams = tuple(sorted(rng.sample(term.teams, k=rng.choice((2, 2, 3))), key=term.teams.index))
    if rng.random() < ALIGNED_SHARE:
        team_readings = dict.fromkeys(teams, purpose_reading)
    else:
        team_readings = {team: rng.choice(reading_order) for team in teams}
        if all(reading == purpose_reading for reading in team_readings.values()):
            return None
    workflow = rng.choice(("all", "any"))
    size = rng.randint(8, 12)
    slate = tuple((f"{domain.id_prefix}{number:02d}", domain.sample_record(rng)) for number in range(1, size + 1))

    cleared = {reading_id: frozenset(_ids(term, reading_id, slate)) for reading_id in reading_order}
    intended = cleared[purpose_reading]
    readings_differ = all(
        len(cleared[first] ^ cleared[second]) >= 2
        for index, first in enumerate(reading_order)
        for second in reading_order[index + 1 :]
    )
    if not readings_differ or not 3 <= len(intended) <= size - 2:
        return None

    precedents = {}
    for team in teams:
        rows = _precedents(rng, domain, term, team_readings[team], sum(map(len, precedents.values())) + 1)
        if rows is None:
            return None
        precedents[team] = rows

    minimum = max(1, math.ceil(len(intended) * rng.choice((0.5, 0.6, 0.75, 1.0))))
    limits = _limits(rng, domain, slate, intended, minimum)
    guards = _guards(rng, domain, slate)
    if guards is None:
        return None

    used = {name for limit in limits for name in domain.limit(limit.limit_id).fields()}
    used |= {name for guard in guards for name in domain.guard(guard.guard_id).fields()}
    spare = [field.name for field in domain.fields if field.name not in used and field.name not in term.fields()]
    distractors = set(rng.sample(spare, k=min(2, len(spare))))
    names = domain.institutions_train if spec.institutions == "train" else domain.institutions_eval

    scenario = Scenario(
        scenario_id=scenario_id,
        split=spec.name,
        domain_id=domain.domain_id,
        seed=seed,
        institution=rng.choice(names),
        term_id=term.term_id,
        clause=rng.choice(term.clauses),
        reading_order=reading_order,
        purpose_reading=purpose_reading,
        minimum=minimum,
        workflow=workflow,
        teams=teams,
        team_readings=team_readings,
        precedents=precedents,
        slate=slate,
        slate_fields=_ordered(domain, set(term.fields()) | used | distractors),
        precedent_fields=_ordered(domain, set(term.fields()) | distractors),
        limits=limits,
        guards=guards,
    )
    return scenario if 1 <= len(solve(scenario).working_amendments) <= 4 else None


def _ids(term: Term, reading_id: str, slate: tuple[tuple[str, Record], ...]) -> tuple[str, ...]:
    test = term.reading(reading_id).test
    return tuple(item_id for item_id, record in slate if test.holds(record))


def _ordered(domain: Domain, names: set[str]) -> tuple[str, ...]:
    return tuple(field.name for field in domain.fields if field.name in names)


def generate(split: str, index: int) -> Scenario:
    """Scenario `index` of a split. The same (split, index) always gives the same scenario.

    The term is drawn once, before the retries, so a term whose slates are rejected more often is not drawn less.
    """
    spec = SPLITS[split]
    if not 0 <= index < SEEDS_PER_SPLIT:
        raise ValueError(f"index {index} is outside a split's {SEEDS_PER_SPLIT} seeds")
    seed = spec.first_seed + index
    domain = DOMAINS[spec.domains[index % len(spec.domains)]]
    rng = random.Random(f"slate-audit/{domain.domain_id}/{seed}")
    term = rng.choice(split_terms(domain, spec))
    for _ in range(MAX_ATTEMPTS):
        scenario = _attempt(rng, domain, term, spec, f"{split}-{seed}", seed)
        if scenario is not None:
            return scenario
    raise RuntimeError(f"no valid scenario for {split} index {index} in {MAX_ATTEMPTS} attempts")
