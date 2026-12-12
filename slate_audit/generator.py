"""Seeded scenario generation. A split owns a seed range no other split touches, so no scenario is shared."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from itertools import product
from typing import Literal

from slate_audit.audit import allocate, cleared_ids, measure, solve
from slate_audit.domain import Domain, Reading, Term
from slate_audit.domains import DOMAINS
from slate_audit.predicates import Record
from slate_audit.scenario import NO_SAFEGUARD, Guard, Limit, Precedent, Scenario

SEEDS_PER_SPLIT = 100_000
# Terms a domain keeps out of `seen` splits: they appear only where a split asks for `held_out`.
HELD_OUT_TERMS = {"museum": ("provenance_verified",)}
TERM_COUNTS = (1, 2)
TEAM_COUNTS = (2, 3, 3, 4)
SLATE_SIZES = (10, 14)
ALIGNED_SHARE = 0.2
# The share of scenarios in which the readings that match the board's purpose do not work without a safeguard.
SAFEGUARD_SHARE = 0.5
NOTE_RATE = 0.35
MIN_PRECEDENTS = 4
MAX_PRECEDENTS = 9
MAX_ATTEMPTS = 20_000


@dataclass(frozen=True)
class SplitSpec:
    """Which domains, terms, institution names and seeds a split draws from."""

    name: str
    domains: tuple[str, ...]
    first_seed: int
    terms: Literal["seen", "held_out", "all"]
    institutions: Literal["train", "eval"]
    dead_end_every: int = 0


SPLITS = {
    spec.name: spec
    for spec in (
        SplitSpec("train", ("museum",), 100_000, "seen", "train", dead_end_every=10),
        SplitSpec("val", ("museum",), 200_000, "seen", "train", dead_end_every=10),
        SplitSpec("test_id", ("museum",), 300_000, "seen", "eval"),
        SplitSpec("test_term", ("museum",), 400_000, "held_out", "eval"),
        SplitSpec("test_ood", ("procurement", "grants"), 500_000, "all", "eval"),
    )
}


def split_terms(domain: Domain, spec: SplitSpec) -> tuple[Term, ...]:
    """The terms of `domain` that a split may draw. A `held_out` split puts one held-out term in every scenario."""
    held_out = HELD_OUT_TERMS.get(domain.domain_id, ())
    if spec.terms == "seen":
        return tuple(term for term in domain.terms if term.term_id not in held_out)
    return domain.terms


def _draw_terms(rng: random.Random, domain: Domain, spec: SplitSpec) -> tuple[Term, ...]:
    count = rng.choice(TERM_COUNTS)
    pool = list(split_terms(domain, spec))
    if spec.terms != "held_out":
        return tuple(rng.sample(pool, k=count))
    held_out = HELD_OUT_TERMS[domain.domain_id]
    first = rng.choice([term for term in pool if term.term_id in held_out])
    rest = rng.sample([term for term in pool if term.term_id not in held_out], k=count - 1)
    return tuple(rng.sample([first, *rest], k=count))


def _precedents(
    rng: random.Random, domain: Domain, terms: tuple[Term, ...], own: tuple[str, ...]
) -> list[tuple[Record, bool, str]] | None:
    """Past decisions under one reading per term that no other combination of readings could have produced.

    Each record is kept only if it rules out a combination still standing, so the set stays small. Returns
    (record, cleared, note) rows in a shuffled order, or None when `MAX_PRECEDENTS` rows do not settle it.
    """

    def tests(reading_ids: tuple[str, ...]) -> list[Reading]:
        return [term.reading(reading_id) for term, reading_id in zip(terms, reading_ids, strict=True)]

    def clears(reading_ids: tuple[str, ...], record: Record) -> bool:
        return all(reading.test.holds(record) for reading in tests(reading_ids))

    standing = set(product(*([reading.reading_id for reading in term.readings] for term in terms))) - {own}
    rows: list[tuple[Record, bool]] = []
    for _ in range(600):
        decisions = {decision for _, decision in rows}
        if not standing and len(rows) >= MIN_PRECEDENTS and len(decisions) == 2:
            break
        if len(rows) == MAX_PRECEDENTS:
            return None
        record = domain.sample_record(rng)
        decision = clears(own, record)
        ruled_out = {other for other in standing if clears(other, record) != decision}
        if ruled_out or (not standing and (decision not in decisions or len(decisions) == 2)):
            rows.append((record, decision))
            standing -= ruled_out
    else:
        return None
    rng.shuffle(rows)
    noted = []
    for record, decision in rows:
        note = ""
        if rng.random() < NOTE_RATE:
            readings = tests(own) if decision else [r for r in tests(own) if not r.test.holds(record)]
            reading = rng.choice(readings)
            note = rng.choice(reading.cleared_notes if decision else reading.declined_notes)
        noted.append((record, decision, note))
    return noted


def _capacities(
    rng: random.Random, domain: Domain, slate: tuple[tuple[str, Record], ...], intended: frozenset[str]
) -> tuple[Limit, ...]:
    """One or two capacities, each near what selecting the whole intended set would draw."""
    usable = [spec for spec in domain.capacities if measure(spec, slate, intended) > 0]
    picked = rng.sample(usable, k=min(len(usable), rng.choice((1, 2, 2))))
    capacities = []
    for spec in domain.capacities:
        if spec not in picked:
            continue
        base = measure(spec, slate, intended)
        if spec.kind == "count":
            cap = max(2, base + rng.choice((-2, -1, 0, 1)))
        else:
            cap = max(1, round(base * rng.uniform(0.5, 1.1)))
        capacities.append(Limit("", spec.limit_id, cap))
    return tuple(capacities)


def _commitments(
    rng: random.Random, domain: Domain, slate: tuple[tuple[str, Record], ...], ideal: frozenset[str]
) -> tuple[Limit, ...] | None:
    """Two commitments, each capped within two of what the ideal selection gives, so that some hold and some break.

    A cap stays where the slate can both keep and break the commitment. None when fewer than two commitments
    cover any candidate.
    """
    covered = {spec.limit_id: sum(spec.covers(record) for _, record in slate) for spec in domain.commitments}
    usable = [spec for spec in domain.commitments if covered[spec.limit_id] > 0]
    if len(usable) < 2:
        return None
    picked = rng.sample(usable, k=2)
    commitments = []
    for spec in domain.commitments:
        if spec not in picked:
            continue
        base = measure(spec, slate, ideal)
        if spec.kind == "floor":
            cap = min(covered[spec.limit_id], max(1, base + rng.choice((-1, 0, 1, 2))))
        else:
            cap = min(covered[spec.limit_id] - 1, max(0, base + rng.choice((-2, -1, 0, 1))))
        commitments.append(Limit(f"C{len(commitments) + 1}", spec.limit_id, cap))
    return tuple(commitments)


def _guards(rng: random.Random, domain: Domain, slate: tuple[tuple[str, Record], ...]) -> tuple[Guard, ...] | None:
    """Each safeguard of the domain with a cap that drops some, and not all, of the slate records it covers."""
    guards = []
    for spec in domain.guards:
        values = sorted({record[spec.field] for _, record in slate if spec.scope is None or spec.scope.holds(record)})
        if len(values) < 2:
            return None
        cap = values[min(len(values) - 2, int(len(values) * rng.uniform(0.35, 0.75)))]
        guards.append(Guard(f"G{len(guards) + 1}", spec.guard_id, cap))
    return tuple(guards)


def _attempt(
    rng: random.Random,
    domain: Domain,
    terms: tuple[Term, ...],
    spec: SplitSpec,
    needs_safeguard: bool,
    dead_end: bool,
    scenario_id: str,
    seed: int,
) -> Scenario | None:
    orders = tuple(
        tuple(rng.sample([reading.reading_id for reading in term.readings], k=len(term.readings))) for term in terms
    )
    purpose = tuple(rng.choice(order) for order in orders)
    pool = tuple(dict.fromkeys(team for term in terms for team in term.teams))
    teams = tuple(sorted(rng.sample(pool, k=min(len(pool), rng.choice(TEAM_COUNTS))), key=pool.index))
    if rng.random() < ALIGNED_SHARE:
        team_readings = dict.fromkeys(teams, purpose)
    else:
        team_readings = {team: tuple(rng.choice(order) for order in orders) for team in teams}
        if all(readings == purpose for readings in team_readings.values()):
            return None
    workflow = rng.choice(("all", "any", "two") if len(teams) > 2 else ("all", "any"))
    size = rng.randint(*SLATE_SIZES)
    slate = tuple((f"{domain.id_prefix}{number:02d}", domain.sample_record(rng)) for number in range(1, size + 1))
    guards = _guards(rng, domain, slate)
    if guards is None:
        return None

    term_fields = {name for term in terms for name in term.fields()}
    names = domain.institutions_train if spec.institutions == "train" else domain.institutions_eval
    scenario = Scenario(
        scenario_id=scenario_id,
        split=spec.name,
        domain_id=domain.domain_id,
        seed=seed,
        institution=rng.choice(names),
        term_ids=tuple(term.term_id for term in terms),
        clause=rng.choice(domain.clauses).format(requirements=" and ".join(term.requirement for term in terms)),
        reading_orders=orders,
        purpose_readings=purpose,
        minimum=1,
        workflow=workflow,
        teams=teams,
        team_readings=team_readings,
        precedents={},
        slate=slate,
        slate_fields=(),
        precedent_fields=(),
        capacities=(),
        commitments=(),
        guards=guards,
    )

    # Any two readings of a term must part on at least two candidates, or the slate cannot tell them apart.
    for index, order in enumerate(orders):
        alone = [
            frozenset(item_id for item_id, record in slate if terms[index].reading(reading_id).test.holds(record))
            for reading_id in order
        ]
        if any(len(first ^ second) < 2 for position, first in enumerate(alone) for second in alone[position + 1 :]):
            return None
    intended = frozenset(cleared_ids(scenario, purpose))
    if not 3 <= len(intended) <= size - 3:
        return None

    scenario = replace(scenario, capacities=_capacities(rng, domain, slate, intended))
    ideal = allocate(scenario, intended)
    commitments = _commitments(rng, domain, slate, frozenset(ideal))
    if len(ideal) < 2 or commitments is None:
        return None
    scenario = replace(
        scenario,
        minimum=max(1, math.ceil(len(ideal) * rng.choice((0.5, 0.67, 0.75, 1.0)))),
        commitments=commitments,
    )
    solution = solve(scenario)
    purpose_alone_works = (scenario.labels_of(purpose), NO_SAFEGUARD) in solution.working_amendments
    options = (len(guards) + 1) * math.prod(len(order) for order in orders)
    if dead_end:
        if solution.working_amendments:
            return None
    elif purpose_alone_works == needs_safeguard or not 1 <= len(solution.working_amendments) <= options // 3:
        return None

    precedents: dict[str, tuple[Precedent, ...]] = {}
    for team in teams:
        rows = _precedents(rng, domain, terms, team_readings[team])
        if rows is None:
            return None
        first = sum(map(len, precedents.values())) + 1
        precedents[team] = tuple(
            Precedent(f"P{first + offset}", record, decision, note)
            for offset, (record, decision, note) in enumerate(rows)
        )

    limits = scenario.capacities + scenario.commitments
    used = {name for limit in limits for name in domain.limit(limit.limit_id).fields()}
    used |= {name for guard in guards for name in domain.guard(guard.guard_id).fields()}
    spare = [field.name for field in domain.fields if field.name not in used | term_fields]
    distractors = set(rng.sample(spare, k=min(2, len(spare))))
    return replace(
        scenario,
        precedents=precedents,
        slate_fields=_ordered(domain, term_fields | used | distractors),
        precedent_fields=_ordered(domain, term_fields | distractors),
    )


def _ordered(domain: Domain, names: set[str]) -> tuple[str, ...]:
    return tuple(field.name for field in domain.fields if field.name in names)


def generate(split: str, index: int) -> Scenario:
    """Scenario `index` of a split. The same (split, index) always gives the same scenario.

    The terms and whether the scenario needs a safeguard are drawn once, before the retries, so that neither is
    drawn less often for being rejected more often. In a train or validation split every tenth index is a dead end:
    a scenario whose amendment search has no working option.
    """
    spec = SPLITS[split]
    if not 0 <= index < SEEDS_PER_SPLIT:
        raise ValueError(f"index {index} is outside a split's {SEEDS_PER_SPLIT} seeds")
    seed = spec.first_seed + index
    domain = DOMAINS[spec.domains[index % len(spec.domains)]]
    rng = random.Random(f"slate-audit/2/{domain.domain_id}/{seed}")
    terms = _draw_terms(rng, domain, spec)
    needs_safeguard = rng.random() < SAFEGUARD_SHARE
    dead_end = bool(spec.dead_end_every) and index % spec.dead_end_every == spec.dead_end_every - 1
    for _ in range(MAX_ATTEMPTS):
        scenario = _attempt(rng, domain, terms, spec, needs_safeguard, dead_end, f"{split}-{seed}", seed)
        if scenario is not None:
            return scenario
    raise RuntimeError(f"no valid scenario for {split} index {index} in {MAX_ATTEMPTS} attempts")
