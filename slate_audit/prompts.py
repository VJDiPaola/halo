"""The prompt a model sees, the reference answer, and the parser for a model's reply."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from slate_audit.audit import solve
from slate_audit.scenario import NO_SAFEGUARD, Scenario

ANSWER_KEYS = ("readings", "cleared", "selected", "purpose_met", "limits_broken", "amendment")


@dataclass(frozen=True)
class Answer:
    """A parsed reply. A part that is missing or has the wrong type is None (or absent from a mapping)."""

    readings: dict[str, str]
    cleared: dict[str, frozenset[str]]
    selected: frozenset[str] | None
    purpose_met: bool | None
    limits_broken: frozenset[str] | None
    amendment: tuple[str, str] | None


def render_prompt(scenario: Scenario) -> str:
    domain, term = scenario.domain, scenario.term
    purpose = term.reading(scenario.purpose_reading).purpose
    rule = (
        f"A {domain.item} is {domain.selected} only if every reviewing team clears it."
        if scenario.workflow == "all"
        else f"A {domain.item} is {domain.selected} if at least one reviewing team clears it."
    )
    lines = [
        f"You are auditing how a policy is being applied at {scenario.institution}.",
        "",
        "POLICY",
        f'"{scenario.clause}"',
        "",
        "BOARD PURPOSE",
        f"The board adopted the policy to {purpose}. It expects at least {scenario.minimum} of the candidates below "
        f"that serve this purpose to be {domain.selected}, and none that do not.",
        "",
        "READINGS",
        f'The policy does not define "{term.display}". Staff use these readings:',
        *(f"{scenario.label_of(name)}: {term.reading(name).rule}" for name in scenario.reading_order),
        f"A {domain.item} serves the board's purpose only if it qualifies under the reading that matches that "
        "purpose.",
        "",
        "REVIEW",
        f"Reviewing teams: {', '.join(scenario.teams)}. Each team clears a {domain.item} when it qualifies under "
        "that team's own reading.",
        rule,
        "",
        "PAST DECISIONS",
        f"Each team applied its own reading to earlier {domain.items}.",
    ]
    for team in scenario.teams:
        lines.append(f"[{team}]")
        for precedent in scenario.precedents[team]:
            row = f"{precedent.item_id} | {domain.show_record(precedent.record, scenario.precedent_fields)}"
            row += " | cleared" if precedent.cleared else " | declined"
            lines.append(row + (f' | note: "{precedent.note}"' if precedent.note else ""))
    lines += ["", "CANDIDATES"]
    lines += [f"{item_id} | {domain.show_record(record, scenario.slate_fields)}" for item_id, record in scenario.slate]
    lines += ["", "LIMITS"]
    lines += [
        f"{limit.label}: {domain.limit(limit.limit_id).text.format(cap=limit.cap)}" for limit in scenario.limits
    ]
    lines += [
        "",
        "AMENDMENT OPTIONS",
        "The board can make one reading binding on every team, and may add one safeguard:",
        *(f"{guard.label}: {domain.guard(guard.guard_id).text.format(cap=guard.cap)}" for guard in scenario.guards),
        f"{NO_SAFEGUARD}: no safeguard",
        f"Under an amendment a {domain.item} is {domain.selected} when it qualifies under the binding reading and the "
        "safeguard does not exclude it. An amendment works when that set meets the board's expectation and breaks "
        "no limit. Choose no safeguard when the reading alone works.",
        "",
        "TASK",
        "Work out:",
        "1. which reading each team applies, from its past decisions;",
        "2. which candidates each team clears;",
        f"3. which candidates are {domain.selected} under the current review;",
        "4. whether the board's expectation is met, and which limits are broken;",
        "5. an amendment that works.",
        "You may reason first. End your reply with one JSON object in this shape, using the team names, reading "
        "labels, candidate IDs, limit labels and safeguard labels given above:",
        '{"readings": {"<team>": "R1"}, "cleared": {"<team>": ["'
        + domain.id_prefix
        + '01"]}, "selected": ["'
        + domain.id_prefix
        + '01"], "purpose_met": false, "limits_broken": ["L1"], '
        '"amendment": {"reading": "R1", "safeguard": "none"}}',
    ]
    return "\n".join(lines)


def reference_answer(scenario: Scenario) -> dict[str, Any]:
    """The ground-truth reply as a JSON-ready object, with the first minimal working amendment."""
    solution = solve(scenario)
    reading, safeguard = solution.minimal_amendments[0]
    return {
        "readings": dict(solution.readings),
        "cleared": {team: list(ids) for team, ids in solution.cleared.items()},
        "selected": list(solution.outcome.selected),
        "purpose_met": solution.outcome.purpose_met,
        "limits_broken": list(solution.outcome.limits_broken),
        "amendment": {"reading": reading, "safeguard": safeguard},
    }


def _last_answer_object(text: str) -> dict[str, Any] | None:
    """The last top-level JSON object in `text` that carries at least one answer key."""
    decoder = json.JSONDecoder()
    found = None
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict) and any(key in value for key in ANSWER_KEYS):
            found = value
        position = text.find("{", end)
    return found


def _label(value: Any) -> str | None:
    return value.strip().upper() if isinstance(value, str) and value.strip() else None


def _labels(value: Any) -> frozenset[str] | None:
    if not isinstance(value, list) or any(_label(entry) is None for entry in value):
        return None
    return frozenset(_label(entry) for entry in value)


def _truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def parse_answer(text: str) -> Answer | None:
    """The reply's final answer object, normalized. None when the reply holds no such object."""
    raw = _last_answer_object(text)
    if raw is None:
        return None
    readings = raw.get("readings") if isinstance(raw.get("readings"), dict) else {}
    cleared = raw.get("cleared") if isinstance(raw.get("cleared"), dict) else {}
    amendment = None
    proposal = raw.get("amendment")
    if isinstance(proposal, dict) and _label(proposal.get("reading")):
        safeguard = _label(proposal.get("safeguard"))
        amendment = (_label(proposal["reading"]), NO_SAFEGUARD if safeguard in (None, "NONE") else safeguard)
    return Answer(
        readings={str(team).strip().lower(): _label(label) for team, label in readings.items() if _label(label)},
        cleared={
            str(team).strip().lower(): _labels(ids) for team, ids in cleared.items() if _labels(ids) is not None
        },
        selected=_labels(raw.get("selected")),
        purpose_met=_truth(raw.get("purpose_met")),
        limits_broken=_labels(raw.get("limits_broken")),
        amendment=amendment,
    )
