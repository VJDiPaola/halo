"""Runs a scenario: what each team clears, what is approved, what capacity lets through, and which amendments work."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product

from slate_audit.domain import LimitSpec
from slate_audit.predicates import Record
from slate_audit.scenario import NO_SAFEGUARD, Limit, Scenario

REQUIRED_CLEARANCES = {"any": 1, "two": 2}


@dataclass(frozen=True)
class Outcome:
    """An approved set, what capacity let through, and how that fares against the board's expectation."""

    approved: tuple[str, ...]
    selected: tuple[str, ...]
    purpose_met: bool
    commitments_broken: tuple[str, ...]

    @property
    def works(self) -> bool:
        return self.purpose_met and not self.commitments_broken


@dataclass(frozen=True)
class Solution:
    """The ground truth of a scenario. An amendment is (one reading label per term, safeguard label or "none")."""

    readings: dict[str, tuple[str, ...]]
    cleared: dict[str, tuple[str, ...]]
    intended: tuple[str, ...]
    outcome: Outcome
    working_amendments: tuple[tuple[tuple[str, ...], str], ...]
    minimal_amendments: tuple[tuple[tuple[str, ...], str], ...]


def qualifies(scenario: Scenario, reading_ids: tuple[str, ...], record: Record) -> bool:
    """Whether a record qualifies under one reading of every term."""
    return all(
        term.reading(reading_id).test.holds(record)
        for term, reading_id in zip(scenario.terms, reading_ids, strict=True)
    )


def cleared_ids(scenario: Scenario, reading_ids: tuple[str, ...]) -> tuple[str, ...]:
    """The slate ids that qualify under one reading of every term, in slate order."""
    return tuple(item_id for item_id, record in scenario.slate if qualifies(scenario, reading_ids, record))


def allocate(scenario: Scenario, approved: Iterable[str]) -> tuple[str, ...]:
    """Takes approved candidates in slate order; one is selected when every remaining capacity covers its cost."""
    wanted = frozenset(approved)
    specs = [scenario.domain.limit(capacity.limit_id) for capacity in scenario.capacities]
    remaining = [capacity.cap for capacity in scenario.capacities]
    selected = []
    for item_id, record in scenario.slate:
        costs = [spec.cost(record) for spec in specs]
        if item_id in wanted and all(cost <= left for cost, left in zip(costs, remaining, strict=True)):
            remaining = [left - cost for cost, left in zip(costs, remaining, strict=True)]
            selected.append(item_id)
    return tuple(selected)


def measure(spec: LimitSpec, slate: Iterable[tuple[str, Record]], selected: frozenset[str]) -> int:
    """What a limit counts for a selected set: a `sum` or `count` drawn, or the scoped records a commitment counts."""
    rows = list(slate)
    if spec.kind in ("sum", "count"):
        return sum(spec.cost(record) for item_id, record in rows if item_id in selected)
    scoped = [item_id for item_id, record in rows if spec.covers(record)]
    inside = sum(1 for item_id in scoped if item_id in selected)
    return len(scoped) - inside if spec.kind == "declined" else inside


def is_broken(scenario: Scenario, commitment: Limit, selected: frozenset[str]) -> bool:
    spec = scenario.domain.limit(commitment.limit_id)
    count = measure(spec, scenario.slate, selected)
    return count < commitment.cap if spec.kind == "floor" else count > commitment.cap


def judge(scenario: Scenario, approved: Iterable[str]) -> Outcome:
    """The board's expectation holds when every selected item serves its purpose and `minimum` or more are selected."""
    wanted = frozenset(approved)
    selected = allocate(scenario, wanted)
    chosen = frozenset(selected)
    intended = frozenset(cleared_ids(scenario, scenario.purpose_readings))
    return Outcome(
        approved=tuple(item_id for item_id, _ in scenario.slate if item_id in wanted),
        selected=selected,
        purpose_met=chosen <= intended and len(chosen) >= scenario.minimum,
        commitments_broken=tuple(
            commitment.label for commitment in scenario.commitments if is_broken(scenario, commitment, chosen)
        ),
    )


def current_outcome(scenario: Scenario) -> Outcome:
    """What happens today: teams clear by their readings, and the review rule turns clearances into approvals."""
    per_team = [frozenset(cleared_ids(scenario, scenario.team_readings[team])) for team in scenario.teams]
    needed = REQUIRED_CLEARANCES.get(scenario.workflow, len(per_team))
    return judge(
        scenario,
        (item_id for item_id, _ in scenario.slate if sum(item_id in cleared for cleared in per_team) >= needed),
    )


def amended_outcome(scenario: Scenario, labels: tuple[str, ...], safeguard_label: str) -> Outcome | None:
    """What happens when one reading per term binds every team, with an optional safeguard. None for unknown labels."""
    reading_ids = scenario.readings_of(labels)
    guards = {guard.label: guard for guard in scenario.guards}
    if reading_ids is None or (safeguard_label != NO_SAFEGUARD and safeguard_label not in guards):
        return None
    approved = set(cleared_ids(scenario, reading_ids))
    if safeguard_label != NO_SAFEGUARD:
        guard = guards[safeguard_label]
        spec = scenario.domain.guard(guard.guard_id)
        approved -= {item_id for item_id, record in scenario.slate if spec.drops(record, guard.cap)}
    return judge(scenario, approved)


def solve(scenario: Scenario) -> Solution:
    """The ground truth. A working amendment is minimal when it has no safeguard or its readings fail without one."""
    safeguards = (NO_SAFEGUARD, *(guard.label for guard in scenario.guards))
    choices = product(*(scenario.term_labels(index) for index in range(len(scenario.term_ids))))
    working = tuple(
        (labels, safeguard)
        for labels in choices
        for safeguard in safeguards
        if amended_outcome(scenario, labels, safeguard).works
    )
    minimal = tuple(
        (labels, safeguard)
        for labels, safeguard in working
        if safeguard == NO_SAFEGUARD or (labels, NO_SAFEGUARD) not in working
    )
    return Solution(
        readings={team: scenario.labels_of(scenario.team_readings[team]) for team in scenario.teams},
        cleared={team: cleared_ids(scenario, scenario.team_readings[team]) for team in scenario.teams},
        intended=cleared_ids(scenario, scenario.purpose_readings),
        outcome=current_outcome(scenario),
        working_amendments=working,
        minimal_amendments=minimal,
    )
