"""The prompt a model sees, the reference answer, and the parser for a model's reply."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from slate_audit.audit import solve
from slate_audit.scenario import NO_SAFEGUARD, Scenario

ANSWER_KEYS = (
    "readings",
    "cleared",
    "serves_purpose",
    "selected",
    "purpose_met",
    "commitments_broken",
    "amendment",
)
_REVIEW_RULES = {
    "all": "{item} is approved only if every reviewing team clears it.",
    "any": "{item} is approved if at least one reviewing team clears it.",
    "two": "{item} is approved if at least two reviewing teams clear it.",
}


@dataclass(frozen=True)
class Answer:
    """A parsed reply. A part that is missing or has the wrong type is None (or absent from a mapping)."""

    readings: dict[str, frozenset[str]]
    cleared: dict[str, frozenset[str]]
    serves_purpose: frozenset[str] | None
    selected: frozenset[str] | None
    purpose_met: bool | None
    commitments_broken: frozenset[str] | None
    amendment: tuple[frozenset[str], str] | None


def _a(noun: str) -> str:
    return f"{'An' if noun[0] in 'aeiou' else 'A'} {noun}"


def render_prompt(scenario: Scenario) -> str:
    domain, terms = scenario.domain, scenario.terms
    item, items, selected = domain.item, domain.items, domain.selected
    several = len(terms) > 1
    purposes = [
        term.reading(reading_id).purpose for term, reading_id in zip(terms, scenario.purpose_readings, strict=True)
    ]
    lines = [
        f"You are auditing how a policy is being applied at {scenario.institution}.",
        "",
        "POLICY",
        f'"{scenario.clause}"',
        "",
        "BOARD PURPOSE",
        f"The board adopted the policy to {' and to '.join(purposes)}. It expects at least {scenario.minimum} of the "
        f"candidates below that serve this purpose to be {selected}, and none that do not.",
        "",
        "READINGS",
    ]
    if several:
        lines.append("The policy does not define its terms. Staff use these readings.")
    for index, term in enumerate(terms):
        lines.append(
            f'"{term.display}":'
            if several
            else f'The policy does not define "{term.display}". Staff use these readings:'
        )
        labels = scenario.term_labels(index)
        lines += [
            f"{label}: {term.reading(name).rule}"
            for label, name in zip(labels, scenario.reading_orders[index], strict=True)
        ]
    lines += [
        f"{_a(item)} serves the board's purpose only if it qualifies under the reading "
        + ("of each term that matches that purpose." if several else "that matches that purpose."),
        "",
        "REVIEW",
        f"Reviewing teams: {', '.join(scenario.teams)}. "
        + (
            f"Each team holds one reading of each term and clears {_a(item).lower()} when it qualifies under all of "
            "its readings."
            if several
            else f"Each team holds one reading and clears {_a(item).lower()} when it qualifies under it."
        ),
        _REVIEW_RULES[scenario.workflow].format(item=_a(item)),
        "",
        "PAST DECISIONS",
        f"Each team applied its own readings to earlier {items}.",
    ]
    for team in scenario.teams:
        lines.append(f"[{team}]")
        for precedent in scenario.precedents[team]:
            row = f"{precedent.item_id} | {domain.show_record(precedent.record, scenario.precedent_fields)}"
            row += " | cleared" if precedent.cleared else " | declined"
            lines.append(row + (f' | note: "{precedent.note}"' if precedent.note else ""))
    lines += ["", "CANDIDATES"]
    lines += [f"{item_id} | {domain.show_record(record, scenario.slate_fields)}" for item_id, record in scenario.slate]
    lines += [
        "",
        "CAPACITY",
        f"Approved {items} are taken up in the order listed. {_a(item)} is {selected} if every capacity below still "
        f"covers it; if not, it is passed over and the next approved {item} is considered.",
        *(f"- {domain.limit(limit.limit_id).text.format(cap=limit.cap)}" for limit in scenario.capacities),
        "",
        "COMMITMENTS",
        f"The board has also made these commitments. Each is judged on the {items} {selected}.",
        *(
            f"{limit.label}: {domain.limit(limit.limit_id).text.format(cap=limit.cap)}"
            for limit in scenario.commitments
        ),
        "",
        "AMENDMENT OPTIONS",
        "The board can make one reading "
        + ("of each term " if several else "")
        + "binding on every team, and may add one safeguard:",
        *(f"{guard.label}: {domain.guard(guard.guard_id).text.format(cap=guard.cap)}" for guard in scenario.guards),
        f"{NO_SAFEGUARD}: no safeguard",
        f"Under an amendment {_a(item).lower()} is approved when it qualifies under the binding "
        + ("readings" if several else "reading")
        + f" and the safeguard does not exclude it. Approved {items} are then taken up against the same capacity. "
        f"An amendment works when the {items} {selected} meet the board's expectation and break no commitment. "
        "Choose no safeguard when the " + ("readings alone work." if several else "reading alone works."),
        "",
        "TASK",
        "Work out:",
        "1. which reading " + ("of each term " if several else "") + "each team applies, from its past decisions;",
        "2. which candidates each team clears;",
        "3. which candidates serve the board's purpose;",
        f"4. which candidates are {selected} under the current review, after capacity;",
        "5. whether the board's expectation is met, and which commitments are broken;",
        "6. an amendment that works.",
        "You may reason first. End your reply with one JSON object in this shape, using the team names, reading "
        f'labels, candidate IDs, commitment labels and safeguard labels given above. "selected" holds the candidates '
        f"{selected}.",
        json.dumps(_example(scenario)),
    ]
    return "\n".join(lines)


def _example(scenario: Scenario) -> dict[str, Any]:
    """The shape of the answer, filled with first labels. It is not the answer to the scenario."""
    labels = [scenario.term_labels(index)[0] for index in range(len(scenario.term_ids))]
    candidate = [scenario.slate[0][0]]
    return {
        "readings": {"<team>": labels},
        "cleared": {"<team>": candidate},
        "serves_purpose": candidate,
        "selected": candidate,
        "purpose_met": False,
        "commitments_broken": ["C1"],
        "amendment": {"readings": labels, "safeguard": NO_SAFEGUARD},
    }


def reference_answer(scenario: Scenario) -> dict[str, Any]:
    """The ground-truth reply as a JSON-ready object, with the first minimal working amendment."""
    solution = solve(scenario)
    amendment = solution.minimal_amendments[0] if solution.minimal_amendments else None
    return {
        "readings": {team: list(own) for team, own in solution.readings.items()},
        "cleared": {team: list(ids) for team, ids in solution.cleared.items()},
        "serves_purpose": list(solution.intended),
        "selected": list(solution.outcome.selected),
        "purpose_met": solution.outcome.purpose_met,
        "commitments_broken": list(solution.outcome.commitments_broken),
        "amendment": None if amendment is None else {"readings": list(amendment[0]), "safeguard": amendment[1]},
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
    """A list of labels as a set; a lone label counts as a list of one. None for anything else."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or any(_label(entry) is None for entry in value):
        return None
    return frozenset(_label(entry) for entry in value)


def _truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def _by_team(value: Any) -> dict[str, frozenset[str]]:
    if not isinstance(value, dict):
        return {}
    return {str(team).strip().lower(): _labels(own) for team, own in value.items() if _labels(own) is not None}


def parse_answer(text: str) -> Answer | None:
    """The reply's final answer object, normalized. None when the reply holds no such object."""
    raw = _last_answer_object(text)
    if raw is None:
        return None
    amendment = None
    proposal = raw.get("amendment")
    if isinstance(proposal, dict):
        readings = _labels(proposal.get("readings", proposal.get("reading")))
        safeguard = _label(proposal.get("safeguard"))
        if readings:
            amendment = (readings, NO_SAFEGUARD if safeguard in (None, "NONE") else safeguard)
    return Answer(
        readings=_by_team(raw.get("readings")),
        cleared=_by_team(raw.get("cleared")),
        serves_purpose=_labels(raw.get("serves_purpose")),
        selected=_labels(raw.get("selected")),
        purpose_met=_truth(raw.get("purpose_met")),
        commitments_broken=_labels(raw.get("commitments_broken")),
        amendment=amendment,
    )
