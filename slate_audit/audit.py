"""Runs a scenario: what each reading clears, what is selected, which limits break and which amendments work."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from slate_audit.domain import LimitSpec
from slate_audit.predicates import Record
from slate_audit.scenario import NO_SAFEGUARD, Scenario


@dataclass(frozen=True)
class Outcome:
    """A selected set judged against the board's expectation and the limits (by label)."""

    selected: tuple[str, ...]
    purpose_met: bool
    limits_broken: tuple[str, ...]

    @property
    def works(self) -> bool:
        return self.purpose_met and not self.limits_broken


@dataclass(frozen=True)
class Solution:
    """The ground truth of a scenario. An amendment is (reading label, safeguard label or "none")."""

    readings: dict[str, str]
    cleared: dict[str, tuple[str, ...]]
    outcome: Outcome
    working_amendments: tuple[tuple[str, str], ...]
    minimal_amendments: tuple[tuple[str, str], ...]


def cleared_ids(scenario: Scenario, reading_id: str) -> tuple[str, ...]:
    """The slate ids that qualify under one reading, in slate order."""
    test = scenario.term.reading(reading_id).test
    return tuple(item_id for item_id, record in scenario.slate if test.holds(record))


def measure(spec: LimitSpec, slate: Iterable[tuple[str, Record]], selected: frozenset[str]) -> int:
    """What a limit counts for a selected set: a sum, the number selected, or the number of scoped records left out."""
    if spec.kind == "count":
        return len(selected)
    scoped = [(item_id, record) for item_id, record in slate if spec.scope is None or spec.scope.holds(record)]
    if spec.kind == "sum":
        return sum(record[spec.field] for item_id, record in scoped if item_id in selected)
    return sum(1 for item_id, _ in scoped if item_id not in selected)


def judge(scenario: Scenario, selected: Iterable[str]) -> Outcome:
    """The board's expectation holds when every selected item serves its purpose and `minimum` or more are selected."""
    chosen = frozenset(selected)
    intended = frozenset(cleared_ids(scenario, scenario.purpose_reading))
    broken = tuple(
        limit.label
        for limit in scenario.limits
        if measure(scenario.domain.limit(limit.limit_id), scenario.slate, chosen) > limit.cap
    )
    return Outcome(
        selected=tuple(item_id for item_id, _ in scenario.slate if item_id in chosen),
        purpose_met=chosen <= intended and len(chosen) >= scenario.minimum,
        limits_broken=broken,
    )


def current_outcome(scenario: Scenario) -> Outcome:
    """What happens today: each team clears by its own reading, combined by the scenario's review rule."""
    per_team = [frozenset(cleared_ids(scenario, scenario.team_readings[team])) for team in scenario.teams]
    combined = frozenset.intersection(*per_team) if scenario.workflow == "all" else frozenset.union(*per_team)
    return judge(scenario, combined)


def amended_outcome(scenario: Scenario, reading_label: str, safeguard_label: str) -> Outcome | None:
    """What happens when one reading binds every team, with an optional safeguard. None for an unknown label."""
    reading_id = scenario.reading_of(reading_label)
    guards = {guard.label: guard for guard in scenario.guards}
    if reading_id is None or (safeguard_label != NO_SAFEGUARD and safeguard_label not in guards):
        return None
    qualifying = set(cleared_ids(scenario, reading_id))
    if safeguard_label != NO_SAFEGUARD:
        guard = guards[safeguard_label]
        spec = scenario.domain.guard(guard.guard_id)
        qualifying -= {item_id for item_id, record in scenario.slate if spec.drops(record, guard.cap)}
    return judge(scenario, qualifying)


def solve(scenario: Scenario) -> Solution:
    """The ground truth. A working amendment is minimal when it has no safeguard or its reading fails without one."""
    safeguards = (NO_SAFEGUARD, *(guard.label for guard in scenario.guards))
    working = tuple(
        (reading, safeguard)
        for reading in scenario.reading_labels()
        for safeguard in safeguards
        if amended_outcome(scenario, reading, safeguard).works
    )
    minimal = tuple(
        (reading, safeguard)
        for reading, safeguard in working
        if safeguard == NO_SAFEGUARD or (reading, NO_SAFEGUARD) not in working
    )
    return Solution(
        readings={team: scenario.label_of(scenario.team_readings[team]) for team in scenario.teams},
        cleared={team: cleared_ids(scenario, scenario.team_readings[team]) for team in scenario.teams},
        outcome=current_outcome(scenario),
        working_amendments=working,
        minimal_amendments=minimal,
    )
