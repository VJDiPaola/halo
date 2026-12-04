"""A scenario: one policy clause, each team's hidden reading, their past decisions, a slate, limits and safeguards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from slate_audit.domain import Domain, Term
from slate_audit.domains import DOMAINS
from slate_audit.predicates import Record

NO_SAFEGUARD = "none"


@dataclass(frozen=True)
class Precedent:
    """An earlier candidate and what one team decided about it."""

    item_id: str
    record: Record
    cleared: bool
    note: str


@dataclass(frozen=True)
class Limit:
    label: str
    limit_id: str
    cap: int


@dataclass(frozen=True)
class Guard:
    label: str
    guard_id: str
    cap: int


@dataclass(frozen=True)
class Scenario:
    """`team_readings` and `purpose_reading` hold reading ids; the prompt shows readings only as R1, R2, ... labels."""

    scenario_id: str
    split: str
    domain_id: str
    seed: int
    institution: str
    term_id: str
    clause: str
    reading_order: tuple[str, ...]
    purpose_reading: str
    minimum: int
    workflow: Literal["all", "any"]
    teams: tuple[str, ...]
    team_readings: dict[str, str]
    precedents: dict[str, tuple[Precedent, ...]]
    slate: tuple[tuple[str, Record], ...]
    slate_fields: tuple[str, ...]
    precedent_fields: tuple[str, ...]
    limits: tuple[Limit, ...]
    guards: tuple[Guard, ...]

    @property
    def domain(self) -> Domain:
        return DOMAINS[self.domain_id]

    @property
    def term(self) -> Term:
        return self.domain.term(self.term_id)

    def label_of(self, reading_id: str) -> str:
        return f"R{self.reading_order.index(reading_id) + 1}"

    def reading_labels(self) -> tuple[str, ...]:
        return tuple(self.label_of(reading_id) for reading_id in self.reading_order)

    def reading_of(self, label: str) -> str | None:
        """The reading id behind a label, or None for a label the scenario does not have."""
        labels = self.reading_labels()
        return self.reading_order[labels.index(label)] if label in labels else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        return cls(
            scenario_id=data["scenario_id"],
            split=data["split"],
            domain_id=data["domain_id"],
            seed=data["seed"],
            institution=data["institution"],
            term_id=data["term_id"],
            clause=data["clause"],
            reading_order=tuple(data["reading_order"]),
            purpose_reading=data["purpose_reading"],
            minimum=data["minimum"],
            workflow=data["workflow"],
            teams=tuple(data["teams"]),
            team_readings=dict(data["team_readings"]),
            precedents={
                team: tuple(Precedent(**precedent) for precedent in rows) for team, rows in data["precedents"].items()
            },
            slate=tuple((item_id, record) for item_id, record in data["slate"]),
            slate_fields=tuple(data["slate_fields"]),
            precedent_fields=tuple(data["precedent_fields"]),
            limits=tuple(Limit(**limit) for limit in data["limits"]),
            guards=tuple(Guard(**guard) for guard in data["guards"]),
        )
