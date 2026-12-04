"""Deterministic worked derivations in the analysis channel for policy-audit scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from slate_audit.audit import (
    REQUIRED_CLEARANCES,
    Solution,
    amended_outcome,
    cleared_ids,
    is_broken,
    measure,
    qualifies,
    solve,
)
from slate_audit.scenario import NO_SAFEGUARD, Scenario


@dataclass(frozen=True)
class DerivedAudit:
    """A worked derivation and the matching ground-truth answer JSON object."""

    thinking: str
    answer: dict[str, Any]


def _fmt_ids(ids: tuple[str, ...] | list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _step_purpose(scenario: Scenario) -> list[str]:
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    lines = ["Step 1 - Board purpose readings:"]
    for index, (term, reading_id) in enumerate(zip(scenario.terms, scenario.purpose_readings, strict=True)):
        lines.append(f'- "{term.display}": "{term.reading(reading_id).purpose}" -> {purpose_labels[index]}')
    lines.append(f"Purpose readings: {', '.join(purpose_labels)}.")
    return lines


def _step_team_readings(scenario: Scenario, solution: Solution) -> list[str]:
    lines = ["", "Step 2 - Team readings from past decisions:"]
    for team in scenario.teams:
        precedents = scenario.precedents[team]
        cleared = [row for row in precedents if row.cleared]
        declined = [row for row in precedents if not row.cleared]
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
        lines.append(f"- [{team}] cleared [{cleared_ids_str}]: {'; '.join(notes)}.")
        candidates = list(product(*surviving))
        for row in declined:
            if len(candidates) <= 1:
                break
            eliminated = [
                combo
                for combo in candidates
                if qualifies(scenario, scenario.readings_of(combo) or (), row.record)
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
    lines = ["", "Step 3 - Candidate qualifications and review:"]
    for index, term in enumerate(scenario.terms):
        for label, reading_id in zip(scenario.term_labels(index), scenario.reading_orders[index], strict=True):
            test = term.reading(reading_id).test
            ids = [item_id for item_id, record in scenario.slate if test.holds(record)]
            lines.append(f"- {label}: {_fmt_ids(ids)}")
    for team in scenario.teams:
        joined = " & ".join(solution.readings[team])
        lines.append(f"- cleared[{team}] ({joined}): {_fmt_ids(solution.cleared[team])}")
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    lines.append(f"- serves_purpose ({' & '.join(purpose_labels)}): {_fmt_ids(solution.intended)}")
    needed = REQUIRED_CLEARANCES.get(scenario.workflow, len(scenario.teams))
    lines.append(f"- approved (>= {needed} of {len(scenario.teams)} teams): {_fmt_ids(solution.outcome.approved)}")
    return lines


def _capacity_label(scenario: Scenario, limit_id: str) -> str:
    spec = scenario.domain.limit(limit_id)
    if spec.field is None:
        return "count"
    return next(field.label for field in scenario.domain.fields if field.name == spec.field)


def _step_allocation(scenario: Scenario, solution: Solution) -> list[str]:
    specs = [scenario.domain.limit(cap.limit_id) for cap in scenario.capacities]
    remaining = [cap.cap for cap in scenario.capacities]
    cap_names = [_capacity_label(scenario, cap.limit_id) for cap in scenario.capacities]
    start = ", ".join(f"{name}={left}" for name, left in zip(cap_names, remaining, strict=True))
    lines = ["", f"Step 4 - Ordered capacity allocation (start: {start}):"]
    records = dict(scenario.slate)
    for item_id in solution.outcome.approved:
        costs = [spec.cost(records[item_id]) for spec in specs]
        cost_str = ", ".join(f"{name}={cost}" for name, cost in zip(cap_names, costs, strict=True))
        over = next(
            (
                f"{name} {cost}>{left}"
                for name, cost, left in zip(cap_names, costs, remaining, strict=True)
                if cost > left
            ),
            None,
        )
        if over is None:
            remaining = [left - cost for cost, left in zip(costs, remaining, strict=True)]
            rem_str = ", ".join(f"{name}={left}" for name, left in zip(cap_names, remaining, strict=True))
            lines.append(f"- {item_id} (cost {cost_str}): selected -> remaining {rem_str}")
        else:
            lines.append(f"- {item_id} (cost {cost_str}): skipped ({over})")
    if not solution.outcome.approved:
        lines.append("- No approved candidates.")
    lines.append(f"Selected: {_fmt_ids(solution.outcome.selected)}.")
    return lines


def _step_outcome(scenario: Scenario, solution: Solution) -> list[str]:
    selected = solution.outcome.selected
    selected_set = frozenset(selected)
    intended_set = frozenset(solution.intended)
    off_purpose = [item_id for item_id in selected if item_id not in intended_set]
    lines = ["", "Step 5 - Board expectation and commitments:"]
    if off_purpose:
        lines.append(f"- Off-purpose selected: {_fmt_ids(off_purpose)} -> purpose_met = false.")
    elif len(selected) < scenario.minimum:
        lines.append(
            f"- All {len(selected)} selected serve purpose, below minimum {scenario.minimum} -> purpose_met = false."
        )
    else:
        lines.append(
            f"- All {len(selected)} selected serve purpose and {len(selected)} >= {scenario.minimum}"
            " -> purpose_met = true."
        )
    for commitment in scenario.commitments:
        spec = scenario.domain.limit(commitment.limit_id)
        count = measure(spec, scenario.slate, selected_set)
        bound = f">= {commitment.cap}" if spec.kind == "floor" else f"<= {commitment.cap}"
        verdict = "broken" if is_broken(scenario, commitment, selected_set) else "holds"
        lines.append(f"- {commitment.label}: count={count}, need {bound} -> {verdict}.")
    lines.append(f"Commitments broken: {_fmt_ids(solution.outcome.commitments_broken)}.")
    return lines


def _failure_reason(scenario: Scenario, solution: Solution, labels: tuple[str, ...], safeguard: str) -> str:
    outcome = amended_outcome(scenario, labels, safeguard)
    if outcome is None:
        return "invalid amendment"
    intended_set = frozenset(solution.intended)
    reasons: list[str] = []
    off = [item_id for item_id in outcome.selected if item_id not in intended_set]
    if off:
        reasons.append(f"off-purpose {_fmt_ids(off)}")
    if len(outcome.selected) < scenario.minimum:
        reasons.append(f"count {len(outcome.selected)} < {scenario.minimum}")
    if outcome.commitments_broken:
        reasons.append(f"breaks {_fmt_ids(outcome.commitments_broken)}")
    return ", ".join(reasons)


def _step_amendment(scenario: Scenario, solution: Solution) -> tuple[list[str], tuple[tuple[str, ...], str]]:
    lines = ["", "Step 6 - Minimal working amendment:"]
    purpose_labels = scenario.labels_of(scenario.purpose_readings)
    all_choices = list(product(*(scenario.term_labels(index) for index in range(len(scenario.term_ids)))))
    ordered_choices = [purpose_labels, *(choice for choice in all_choices if choice != purpose_labels)]
    safeguards = (NO_SAFEGUARD, *(guard.label for guard in scenario.guards))
    guards_by_label = {guard.label: guard for guard in scenario.guards}

    for labels in ordered_choices:
        reading_ids = scenario.readings_of(labels) or ()
        base_ids = cleared_ids(scenario, reading_ids)
        for safeguard in safeguards:
            outcome = amended_outcome(scenario, labels, safeguard)
            if outcome is None:
                continue
            tag = f"({', '.join(labels)}, {safeguard})"
            drop_note = ""
            if safeguard != NO_SAFEGUARD:
                guard = guards_by_label[safeguard]
                spec = scenario.domain.guard(guard.guard_id)
                dropped = [
                    item_id
                    for item_id, record in scenario.slate
                    if item_id in base_ids and spec.drops(record, guard.cap)
                ]
                drop_note = f" (drops {_fmt_ids(dropped)})"
            if outcome.works:
                lines.append(
                    f"- {tag}{drop_note}: approved [{_fmt_ids(outcome.approved)}] -> selected "
                    f"[{_fmt_ids(outcome.selected)}]; purpose_met=true, commitments_broken=none -> minimal working."
                )
                if (labels, safeguard) not in solution.minimal_amendments:
                    raise RuntimeError(f"amendment {tag} is not minimal in {scenario.scenario_id}")
                return lines, (labels, safeguard)
            reason = _failure_reason(scenario, solution, labels, safeguard)
            lines.append(f"- {tag}{drop_note}: selected [{_fmt_ids(outcome.selected)}] -> fails ({reason}).")
    raise RuntimeError(f"no working amendment found for {scenario.scenario_id}")


def derive_audit(scenario: Scenario) -> DerivedAudit:
    """Build the worked derivation and matching ground-truth answer JSON object for `scenario`."""
    solution = solve(scenario)
    amendment_lines, (amend_labels, safeguard) = _step_amendment(scenario, solution)
    lines = [
        *_step_purpose(scenario),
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
        "amendment": {"readings": list(amend_labels), "safeguard": safeguard},
    }
    return DerivedAudit(thinking="\n".join(lines), answer=answer)


def render_derivation(scenario: Scenario) -> str:
    """The worked derivation string for `scenario`."""
    return derive_audit(scenario).thinking
