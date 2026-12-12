"""Deterministic worked derivations in the analysis channel for policy-audit scenarios.

Each line is one lookup or one comparison on a value the prompt shows: every reading is first written as a
check on a field, every past decision and candidate is then run through every check with the value it read,
and the later steps only collect those verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from slate_audit.audit import (
    REQUIRED_CLEARANCES,
    Outcome,
    Solution,
    amended_outcome,
    cleared_ids,
    is_broken,
    measure,
    qualifies,
    solve,
)
from slate_audit.domain import FieldSpec
from slate_audit.predicates import AllOf, Predicate, Record
from slate_audit.scenario import NO_SAFEGUARD, Limit, Scenario

_OPS = {"ge": ">=", "le": "<=", "gt": ">", "lt": "<", "eq": "=", "ne": "is not"}


@dataclass(frozen=True)
class DerivedAudit:
    """A worked derivation and the matching ground-truth answer JSON object."""

    thinking: str
    answer: dict[str, Any]


def _fmt_ids(ids: tuple[str, ...] | list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _field(scenario: Scenario, name: str) -> FieldSpec:
    return next(spec for spec in scenario.domain.fields if spec.name == name)


def _check_text(scenario: Scenario, test: Predicate) -> str:
    """A reading's test as the prompt's own field labels and values: `clients who are residents >= 60%`."""
    parts = []
    for cond in test.parts if isinstance(test, AllOf) else (test,):
        spec = _field(scenario, cond.field)
        if cond.op == "in":
            parts.append(f"{spec.label} is one of: {', '.join(cond.value)}")
        else:
            parts.append(f"{spec.label} {_OPS[cond.op]} {spec.show(cond.value)}")
    return " and ".join(parts)


def _values_read(scenario: Scenario, test: Predicate, record: Record, shown: tuple[str, ...]) -> str:
    """The values a test reads off a record, as the prompt shows them; labelled when the test reads several."""
    names = test.fields()
    if any(name not in shown for name in names):
        raise RuntimeError(f"a reading of {scenario.scenario_id} tests a field its prompt does not show: {names}")
    if len(names) == 1:
        return _field(scenario, names[0]).show(record[names[0]])
    return ", ".join(f"{_field(scenario, name).label} {_field(scenario, name).show(record[name])}" for name in names)


def _verdicts(scenario: Scenario, record: Record, shown: tuple[str, ...]) -> str:
    """Every reading of every term run on one record: `A1 yes (85%), A2 no (no), B1 yes (3)`."""
    cells = []
    for index, term in enumerate(scenario.terms):
        for label, reading_id in zip(scenario.term_labels(index), scenario.reading_orders[index], strict=True):
            test = term.reading(reading_id).test
            verdict = "yes" if test.holds(record) else "no"
            cells.append(f"{label} {verdict} ({_values_read(scenario, test, record, shown)})")
    return ", ".join(cells)


def _step_readings(scenario: Scenario) -> list[str]:
    lines = ["Step 1 - Readings as checks, and the board's purpose:"]
    for index, term in enumerate(scenario.terms):
        for label, reading_id in zip(scenario.term_labels(index), scenario.reading_orders[index], strict=True):
            lines.append(f"- {label}: {_check_text(scenario, term.reading(reading_id).test)}")
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    for index, (term, reading_id) in enumerate(zip(scenario.terms, scenario.purpose_readings, strict=True)):
        lines.append(f'- purpose, "{term.display}": "{term.reading(reading_id).purpose}" -> {purpose_labels[index]}')
    lines.append(f"Purpose readings: {', '.join(purpose_labels)}.")
    return lines


def _step_team_readings(scenario: Scenario, solution: Solution) -> list[str]:
    lines = ["", "Step 2 - Team readings from past decisions:"]
    for team in scenario.teams:
        precedents = scenario.precedents[team]
        cleared = [row for row in precedents if row.cleared]
        declined = [row for row in precedents if not row.cleared]
        lines.append(f"[{team}]")
        for row in precedents:
            decision = "cleared" if row.cleared else "declined"
            lines.append(f"- {row.item_id} {decision}: {_verdicts(scenario, row.record, scenario.precedent_fields)}")
        surviving: list[list[str]] = []
        notes: list[str] = []
        for index, term in enumerate(scenario.terms):
            kept: list[str] = []
            dropped: list[str] = []
            for label, reading_id in zip(scenario.term_labels(index), scenario.reading_orders[index], strict=True):
                test = term.reading(reading_id).test
                failed = next((row.item_id for row in cleared if not test.holds(row.record)), None)
                if failed is None:
                    kept.append(label)
                else:
                    dropped.append(f"{label} fails {failed}")
            surviving.append(kept)
            drop_note = f" (drop {', '.join(dropped)})" if dropped else ""
            notes.append(f"{{{', '.join(kept)}}}{drop_note}")
        cleared_ids_str = _fmt_ids([row.item_id for row in cleared])
        lines.append(f"  cleared [{cleared_ids_str}] keep {'; '.join(notes)}.")
        candidates = list(product(*surviving))
        for row in declined:
            if len(candidates) <= 1:
                break
            eliminated = [
                combo for combo in candidates if qualifies(scenario, scenario.readings_of(combo) or (), row.record)
            ]
            if eliminated:
                candidates = [combo for combo in candidates if combo not in eliminated]
                shown = ", ".join("+".join(combo) for combo in eliminated)
                lines.append(f"  declined {row.item_id} rules out {shown}.")
        if candidates != [solution.readings[team]]:
            raise RuntimeError(f"precedent deduction for {team} in {scenario.scenario_id} got {candidates}")
        lines.append(f"  -> {team}: {', '.join(candidates[0])}.")
    return lines


def _step_candidates(scenario: Scenario, solution: Solution) -> list[str]:
    needed = REQUIRED_CLEARANCES.get(scenario.workflow, len(scenario.teams))
    lines = ["", f"Step 3 - Candidates (approved when >= {needed} of {len(scenario.teams)} teams clear):"]
    cleared = {team: frozenset(ids) for team, ids in solution.cleared.items()}
    intended = frozenset(solution.intended)
    approved = frozenset(solution.outcome.approved)
    for item_id, record in scenario.slate:
        teams = ", ".join(f"{team} {'yes' if item_id in cleared[team] else 'no'}" for team in scenario.teams)
        lines.append(
            f"- {item_id}: {_verdicts(scenario, record, scenario.slate_fields)} => {teams}; "
            f"purpose {'yes' if item_id in intended else 'no'}; "
            f"{'approved' if item_id in approved else 'not approved'}"
        )
    for team in scenario.teams:
        joined = " & ".join(solution.readings[team])
        lines.append(f"- cleared[{team}] ({joined}): {_fmt_ids(solution.cleared[team])}")
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    lines.append(f"- serves_purpose ({' & '.join(purpose_labels)}): {_fmt_ids(solution.intended)}")
    lines.append(f"- approved: {_fmt_ids(solution.outcome.approved)}")
    return lines


def _scope_words(scope: Predicate | None, record: Record) -> list[str]:
    """The text values a scope reads off a record, such as its source or its medium."""
    return [record[name] for name in (scope.fields() if scope else ()) if isinstance(record[name], str)]


def _capacity_label(scenario: Scenario, limit_id: str) -> str:
    spec = scenario.domain.limit(limit_id)
    if spec.field is None:
        return "count"
    return _field(scenario, spec.field).label


def _walk(scenario: Scenario, approved: tuple[str, ...], stop_at: frozenset[str] = frozenset()) -> list[str]:
    """One entry per approved candidate, in slate order, as capacity takes it up or passes it over. The walk
    ends at the first selected candidate in `stop_at`."""
    specs = [scenario.domain.limit(cap.limit_id) for cap in scenario.capacities]
    names = [_capacity_label(scenario, cap.limit_id) for cap in scenario.capacities]
    remaining = [cap.cap for cap in scenario.capacities]
    records = dict(scenario.slate)
    entries = []
    for item_id in approved:
        costs = [spec.cost(records[item_id]) for spec in specs]
        over = next(
            (
                f"{name} {cost} > {left}"
                for name, cost, left in zip(names, costs, remaining, strict=True)
                if cost > left
            ),
            None,
        )
        if over is not None:
            entries.append(f"{item_id} skipped ({over})")
            continue
        remaining = [left - cost for cost, left in zip(costs, remaining, strict=True)]
        # A capacity that covers only some candidates draws nothing for the others; the entry says which kind it is.
        outside = [
            f" ({', '.join(_scope_words(spec.scope, records[item_id]))})"
            if not spec.covers(records[item_id]) and _scope_words(spec.scope, records[item_id])
            else ""
            for spec in specs
        ]
        cost_str = ", ".join(f"{name} {cost}{note}" for name, cost, note in zip(names, costs, outside, strict=True))
        left_str = ", ".join(f"{name}={left}" for name, left in zip(names, remaining, strict=True))
        entries.append(f"{item_id} ({cost_str}) -> {left_str}")
        if item_id in stop_at:
            break
    return entries


def _capacity_start(scenario: Scenario) -> str:
    return ", ".join(f"{_capacity_label(scenario, cap.limit_id)}={cap.cap}" for cap in scenario.capacities)


def _step_allocation(scenario: Scenario, solution: Solution) -> list[str]:
    lines = ["", f"Step 4 - Ordered capacity allocation (start: {_capacity_start(scenario)}):"]
    lines += [f"- {entry}" for entry in _walk(scenario, solution.outcome.approved)]
    if not solution.outcome.approved:
        lines.append("- No approved candidates.")
    lines.append(f"Selected: {_fmt_ids(solution.outcome.selected)}.")
    return lines


def _expectation(scenario: Scenario, solution: Solution, selected: tuple[str, ...]) -> str:
    intended = frozenset(solution.intended)
    off_purpose = [item_id for item_id in selected if item_id not in intended]
    if off_purpose:
        return f"Off-purpose selected: {_fmt_ids(off_purpose)} -> purpose_met = false."
    if len(selected) < scenario.minimum:
        return f"All {len(selected)} selected serve purpose, below minimum {scenario.minimum} -> purpose_met = false."
    return (
        f"All {len(selected)} selected serve purpose and {len(selected)} >= {scenario.minimum} -> purpose_met = true."
    )


def _commitment(scenario: Scenario, commitment: Limit, selected: tuple[str, ...]) -> str:
    """One commitment with the candidates it counts, each with the value that puts it in scope."""
    spec = scenario.domain.limit(commitment.limit_id)
    chosen = frozenset(selected)

    def tagged(item_id: str, record: Record) -> str:
        words = _scope_words(spec.scope, record)
        return f"{item_id} ({', '.join(words)})" if words else item_id

    scoped = [(item_id, record) for item_id, record in scenario.slate if spec.covers(record)]
    count = measure(spec, scenario.slate, chosen)
    if spec.kind == "declined":
        left_out = [item_id for item_id, _ in scoped if item_id not in chosen]
        counted = (
            f"in scope: {_fmt_ids([tagged(item_id, record) for item_id, record in scoped])}; "
            f"not selected: {_fmt_ids(left_out)}"
        )
    else:
        inside = [tagged(item_id, record) for item_id, record in scoped if item_id in chosen]
        counted = f"selected in scope: {_fmt_ids(inside)}"
    bound = f">= {commitment.cap}" if spec.kind == "floor" else f"<= {commitment.cap}"
    verdict = "broken" if is_broken(scenario, commitment, chosen) else "holds"
    return f"{commitment.label}: {counted} -> count={count}, need {bound} -> {verdict}."


def _step_outcome(scenario: Scenario, solution: Solution) -> list[str]:
    selected = solution.outcome.selected
    lines = ["", "Step 5 - Board expectation and commitments:", f"- {_expectation(scenario, solution, selected)}"]
    lines += [f"- {_commitment(scenario, commitment, selected)}" for commitment in scenario.commitments]
    lines.append(f"Commitments broken: {_fmt_ids(solution.outcome.commitments_broken)}.")
    return lines


def _attempt(
    scenario: Scenario,
    solution: Solution,
    labels: tuple[str, ...],
    safeguard: str,
    outcome: Outcome,
    position: int,
    total: int,
) -> list[str]:
    """One amendment worked through: who is approved, the capacity walk, the expectation and the commitments."""
    intended = frozenset(solution.intended)
    base_ids = cleared_ids(scenario, scenario.readings_of(labels) or ())
    head = f"- {position}/{total} ({', '.join(labels)}, {safeguard}): approved ({' & '.join(labels)}) {_fmt_ids(base_ids)}"
    if safeguard != NO_SAFEGUARD:
        guard = next(guard for guard in scenario.guards if guard.label == safeguard)
        spec = scenario.domain.guard(guard.guard_id)
        shown = _field(scenario, spec.field)
        dropped = [
            f"{item_id} ({', '.join([*_scope_words(spec.scope, record), shown.show(record[spec.field])])})"
            for item_id, record in scenario.slate
            if item_id in base_ids and spec.drops(record, guard.cap)
        ]
        head += f"; {safeguard} drops {_fmt_ids(dropped)} -> {_fmt_ids(outcome.approved)}"
    lines = [head + "."]
    off_purpose = [item_id for item_id in outcome.selected if item_id not in intended]
    if off_purpose:
        entries = _walk(scenario, outcome.approved, stop_at=frozenset(off_purpose[:1]))
        lines.append(f"  walk: {'; '.join(entries)}, and {off_purpose[0]} does not serve purpose.")
        lines.append(f"  -> fails (off-purpose {off_purpose[0]}).")
        return lines
    entries = _walk(scenario, outcome.approved)
    walked = "; ".join(entries) if entries else "nothing approved"
    lines.append(f"  walk: {walked}. Selected {_fmt_ids(outcome.selected)}.")
    checks = [_expectation(scenario, solution, outcome.selected)]
    checks += [_commitment(scenario, commitment, outcome.selected) for commitment in scenario.commitments]
    lines.append(f"  {' '.join(checks)}")
    if outcome.works:
        lines.append("  -> works.")
        return lines
    reasons = []
    if len(outcome.selected) < scenario.minimum:
        reasons.append(f"count {len(outcome.selected)} < {scenario.minimum}")
    if outcome.commitments_broken:
        reasons.append(f"breaks {_fmt_ids(outcome.commitments_broken)}")
    lines.append(f"  -> fails ({', '.join(reasons)}).")
    return lines


def _step_amendment(scenario: Scenario, solution: Solution) -> tuple[list[str], tuple[tuple[str, ...], str] | None]:
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    all_choices = list(product(*(scenario.term_labels(index) for index in range(len(scenario.term_ids)))))
    ordered_choices = [purpose_labels, *(choice for choice in all_choices if choice != purpose_labels)]
    safeguards = (NO_SAFEGUARD, *(guard.label for guard in scenario.guards))
    total = len(ordered_choices) * len(safeguards)
    lines = [
        "",
        f"Step 6 - Minimal working amendment ({total} options; capacity starts again at {_capacity_start(scenario)}):",
    ]

    position = 0
    for labels in ordered_choices:
        for safeguard in safeguards:
            outcome = amended_outcome(scenario, labels, safeguard)
            if outcome is None:
                continue
            position += 1
            lines += _attempt(scenario, solution, labels, safeguard, outcome, position, total)
            if outcome.works:
                if (labels, safeguard) not in solution.minimal_amendments:
                    raise RuntimeError(f"amendment {labels}, {safeguard} is not minimal in {scenario.scenario_id}")
                lines.append(f"Amendment: {', '.join(labels)} with safeguard {safeguard}.")
                return lines, (labels, safeguard)
    if solution.working_amendments:
        raise RuntimeError(f"no working amendment found for {scenario.scenario_id}")
    lines += ["No option works.", "Amendment: none."]
    return lines, None


def derive_audit(scenario: Scenario) -> DerivedAudit:
    """Build the worked derivation and matching ground-truth answer JSON object for `scenario`."""
    solution = solve(scenario)
    amendment_lines, amendment = _step_amendment(scenario, solution)
    lines = [
        *_step_readings(scenario),
        *_step_team_readings(scenario, solution),
        *_step_candidates(scenario, solution),
        *_step_allocation(scenario, solution),
        *_step_outcome(scenario, solution),
        *amendment_lines,
    ]
    answer = {
        "readings": {team: list(own) for team, own in solution.readings.items()},
        "cleared": {team: list(ids) for team, ids in solution.cleared.items()},
        "serves_purpose": list(solution.intended),
        "selected": list(solution.outcome.selected),
        "purpose_met": solution.outcome.purpose_met,
        "commitments_broken": list(solution.outcome.commitments_broken),
        "amendment": None if amendment is None else {"readings": list(amendment[0]), "safeguard": amendment[1]},
    }
    return DerivedAudit(thinking="\n".join(lines), answer=answer)


def render_derivation(scenario: Scenario) -> str:
    """The worked derivation string for `scenario`."""
    return derive_audit(scenario).thinking
