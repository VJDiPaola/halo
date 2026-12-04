"""A scenario: a policy clause of one or more undefined terms, each team's hidden readings, and a slate to ration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from slate_audit.domain import Domain, Term
from slate_audit.domains import DOMAINS
from slate_audit.predicates import Record

NO_SAFEGUARD = "none"
TERM_LETTERS = "ABC"


@dataclass(frozen=True)
class Precedent:
    """An earlier candidate and what one team decided about it."""

    item_id: str
    record: Record
    cleared: bool
    note: str


@dataclass(frozen=True)
class Limit:
    """A capacity or a commitment with its cap. Only commitments carry a label, since only they can be broken."""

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
    """Readings are held as ids, one per term in `term_ids` order; the prompt shows them as A1, A2, B1, ... labels.

    `workflow` says how many of the reviewing teams must clear a candidate to approve it: every team (`all`),
    one (`any`) or two (`two`).
    """

    scenario_id: str
    split: str
    domain_id: str
    seed: int
    institution: str
    term_ids: tuple[str, ...]
    clause: str
    reading_orders: tuple[tuple[str, ...], ...]
    purpose_readings: tuple[str, ...]
    minimum: int
    workflow: Literal["all", "any", "two"]
    teams: tuple[str, ...]
    team_readings: dict[str, tuple[str, ...]]
    precedents: dict[str, tuple[Precedent, ...]]
    slate: tuple[tuple[str, Record], ...]
    slate_fields: tuple[str, ...]
    precedent_fields: tuple[str, ...]
    capacities: tuple[Limit, ...]
    commitments: tuple[Limit, ...]
    guards: tuple[Guard, ...]

    @property
    def domain(self) -> Domain:
        return DOMAINS[self.domain_id]

    @property
    def terms(self) -> tuple[Term, ...]:
        return tuple(self.domain.term(term_id) for term_id in self.term_ids)

    def labels_of(self, reading_ids: tuple[str, ...]) -> tuple[str, ...]:
        """The labels of one reading per term, in term order."""
        return tuple(
            f"{TERM_LETTERS[index]}{order.index(reading_id) + 1}"
            for index, (order, reading_id) in enumerate(zip(self.reading_orders, reading_ids, strict=True))
        )

    def term_labels(self, index: int) -> tuple[str, ...]:
        return tuple(f"{TERM_LETTERS[index]}{number}" for number in range(1, len(self.reading_orders[index]) + 1))

    def readings_of(self, labels: tuple[str, ...]) -> tuple[str, ...] | None:
        """The reading ids behind one label per term, in term order. None unless `labels` names each term once."""
        if len(labels) != len(self.term_ids):
            return None
        reading_ids = []
        for index, order in enumerate(self.reading_orders):
            own = [label for label in labels if label in self.term_labels(index)]
            if len(own) != 1:
                return None
            reading_ids.append(order[self.term_labels(index).index(own[0])])
        return tuple(reading_ids)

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
            term_ids=tuple(data["term_ids"]),
            clause=data["clause"],
            reading_orders=tuple(tuple(order) for order in data["reading_orders"]),
            purpose_readings=tuple(data["purpose_readings"]),
            minimum=data["minimum"],
            workflow=data["workflow"],
            teams=tuple(data["teams"]),
            team_readings={team: tuple(readings) for team, readings in data["team_readings"].items()},
            precedents={
                team: tuple(Precedent(**precedent) for precedent in rows) for team, rows in data["precedents"].items()
            },
            slate=tuple((item_id, record) for item_id, record in data["slate"]),
            slate_fields=tuple(data["slate_fields"]),
            precedent_fields=tuple(data["precedent_fields"]),
            capacities=tuple(Limit(**limit) for limit in data["capacities"]),
            commitments=tuple(Limit(**limit) for limit in data["commitments"]),
            guards=tuple(Guard(**guard) for guard in data["guards"]),
        )
