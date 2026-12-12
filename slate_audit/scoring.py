"""Deterministic score of a reply against a scenario's ground truth, in [0, 1]."""

from __future__ import annotations

from dataclasses import dataclass

from slate_audit.audit import solve
from slate_audit.prompts import Answer, parse_answer
from slate_audit.scenario import Scenario

WEIGHTS = {
    "readings": 0.15,
    "cleared": 0.15,
    "serves_purpose": 0.10,
    "selected": 0.20,
    "outcome": 0.15,
    "amendment": 0.25,
}
# A working amendment that adds a safeguard its readings do not need.
UNNEEDED_SAFEGUARD_CREDIT = 0.5


@dataclass(frozen=True)
class Score:
    total: float
    parts: dict[str, float]
    parsed: bool


def _informedness(predicted: frozenset[str] | None, gold: frozenset[str], slate: frozenset[str]) -> float:
    """Youden's J over the slate, floored at 0: true-positive rate plus true-negative rate minus 1.

    Naming every candidate, or none, scores 0 whenever the truth holds both kinds, which an overlap measure
    such as F1 does not give.
    """
    if predicted is None:
        return 0.0
    rest = slate - gold
    hit_rate = len(predicted & gold) / len(gold) if gold else 1.0
    reject_rate = len(rest - predicted) / len(rest) if rest else 1.0
    return max(0.0, hit_rate + reject_rate - 1.0)


def _readings(predicted: frozenset[str] | None, gold: tuple[str, ...]) -> float:
    """The share of a team's readings named, and 0 unless the reply names exactly one label per term."""
    if predicted is None or len(predicted) != len(gold):
        return 0.0
    return len(predicted & frozenset(gold)) / len(gold)


def score_answer(scenario: Scenario, answer: Answer | None) -> Score:
    """Each part is in [0, 1]; the total is their weighted sum. A reply with no answer object scores 0.

    A null amendment is right exactly when no amendment works.
    """
    if answer is None:
        return Score(0.0, dict.fromkeys(WEIGHTS, 0.0), parsed=False)
    solution = solve(scenario)
    teams = scenario.teams
    slate = frozenset(item_id for item_id, _ in scenario.slate)
    amendment = 0.0
    if not solution.working_amendments:
        amendment = float(answer.amendment is None)
    elif answer.amendment is not None:
        minimal = {(frozenset(labels), safeguard) for labels, safeguard in solution.minimal_amendments}
        working = {(frozenset(labels), safeguard) for labels, safeguard in solution.working_amendments}
        if answer.amendment in minimal:
            amendment = 1.0
        elif answer.amendment in working:
            amendment = UNNEEDED_SAFEGUARD_CREDIT
    outcome_right = answer.purpose_met is solution.outcome.purpose_met and answer.commitments_broken == frozenset(
        solution.outcome.commitments_broken
    )
    parts = {
        "readings": sum(_readings(answer.readings.get(team), solution.readings[team]) for team in teams) / len(teams),
        "cleared": sum(
            _informedness(answer.cleared.get(team), frozenset(solution.cleared[team]), slate) for team in teams
        )
        / len(teams),
        "serves_purpose": _informedness(answer.serves_purpose, frozenset(solution.intended), slate),
        "selected": _informedness(answer.selected, frozenset(solution.outcome.selected), slate),
        "outcome": float(outcome_right),
        "amendment": amendment,
    }
    return Score(sum(WEIGHTS[name] * value for name, value in parts.items()), parts, parsed=True)


def score_text(scenario: Scenario, reply: str) -> Score:
    return score_answer(scenario, parse_answer(reply))
