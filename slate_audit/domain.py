"""What a domain declares: its record fields, its policy terms and their readings, its limits and safeguards."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from slate_audit.predicates import Predicate, Record, Value


@dataclass(frozen=True)
class FieldSpec:
    """How one record field is shown: `label: <prefix><value><unit>`."""

    name: str
    label: str
    prefix: str = ""
    unit: str = ""

    def show(self, value: Value) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, int):
            return f"{self.prefix}{value}{self.unit}"
        return value


@dataclass(frozen=True)
class Reading:
    """One working definition of a policy term: the rule a team applies and the board purpose it serves."""

    reading_id: str
    rule: str
    purpose: str
    test: Predicate
    cleared_notes: tuple[str, ...]
    declined_notes: tuple[str, ...]


@dataclass(frozen=True)
class Term:
    """A term the policy uses without defining it, and the readings staff give it.

    `requirement` completes "only if it ...", so the requirements of several terms join into one clause.
    """

    term_id: str
    display: str
    requirement: str
    teams: tuple[str, ...]
    readings: tuple[Reading, ...]

    def reading(self, reading_id: str) -> Reading:
        return next(reading for reading in self.readings if reading.reading_id == reading_id)

    def fields(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for reading in self.readings for name in reading.test.fields()))


@dataclass(frozen=True)
class LimitSpec:
    """A capacity that rations what is selected (`sum`, `count`), or a commitment the selected set can break.

    `sum` adds `field` over the selected records in `scope` and `count` counts the selected records. Of the
    commitments, `declined` caps the records in `scope` left unselected, `ceiling` caps the selected records in
    `scope`, and `floor` requires at least `cap` selected records in `scope`.
    """

    limit_id: str
    kind: Literal["sum", "count", "declined", "ceiling", "floor"]
    text: str
    field: str | None = None
    scope: Predicate | None = None

    def fields(self) -> tuple[str, ...]:
        own = (self.field,) if self.field else ()
        return own + (self.scope.fields() if self.scope else ())

    def covers(self, record: Record) -> bool:
        return self.scope is None or self.scope.holds(record)

    def cost(self, record: Record) -> int:
        """What selecting `record` draws from a `sum` or `count` capacity."""
        if self.kind == "count":
            return 1
        return record[self.field] if self.covers(record) else 0


@dataclass(frozen=True)
class GuardSpec:
    """A safeguard the board can add: it drops every record in `scope` whose `field` is above the cap."""

    guard_id: str
    text: str
    field: str
    scope: Predicate | None = None

    def fields(self) -> tuple[str, ...]:
        return (self.field,) + (self.scope.fields() if self.scope else ())

    def drops(self, record: Record, cap: int) -> bool:
        return (self.scope is None or self.scope.holds(record)) and record[self.field] > cap


@dataclass(frozen=True)
class Domain:
    """One institutional setting. `institutions_train` and `institutions_eval` never share a name."""

    domain_id: str
    item: str
    items: str
    selected: str
    id_prefix: str
    clauses: tuple[str, ...]
    fields: tuple[FieldSpec, ...]
    terms: tuple[Term, ...]
    capacities: tuple[LimitSpec, ...]
    commitments: tuple[LimitSpec, ...]
    guards: tuple[GuardSpec, ...]
    institutions_train: tuple[str, ...]
    institutions_eval: tuple[str, ...]
    sample_record: Callable[[random.Random], Record]

    def term(self, term_id: str) -> Term:
        return next(term for term in self.terms if term.term_id == term_id)

    def limit(self, limit_id: str) -> LimitSpec:
        return next(spec for spec in self.capacities + self.commitments if spec.limit_id == limit_id)

    def guard(self, guard_id: str) -> GuardSpec:
        return next(spec for spec in self.guards if spec.guard_id == guard_id)

    def show_record(self, record: Record, shown: tuple[str, ...]) -> str:
        cells = (f"{spec.label}: {spec.show(record[spec.name])}" for spec in self.fields if spec.name in shown)
        return " | ".join(cells)
