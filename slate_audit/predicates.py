"""Predicates over a record: each one runs on a record and names the fields it reads."""

from __future__ import annotations

import operator
from dataclasses import dataclass

Value = bool | int | str | None
Record = dict[str, Value]

_COMPARISONS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}


@dataclass(frozen=True)
class Cond:
    """One comparison on one field. A missing value (None) fails every comparison."""

    field: str
    op: str
    value: bool | int | str | tuple[str, ...]

    def holds(self, record: Record) -> bool:
        actual = record[self.field]
        if actual is None:
            return False
        if self.op == "in":
            return actual in self.value
        return _COMPARISONS[self.op](actual, self.value)

    def fields(self) -> tuple[str, ...]:
        return (self.field,)


@dataclass(frozen=True)
class AllOf:
    """Every part holds."""

    parts: tuple[Cond, ...]

    def holds(self, record: Record) -> bool:
        return all(part.holds(record) for part in self.parts)

    def fields(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for part in self.parts for name in part.fields()))


Predicate = Cond | AllOf
