"""Generation is repeatable, the splits share nothing, and every hidden reading can be recovered."""

import hashlib
import json
from collections import Counter

import pytest

from slate_audit.audit import solve
from slate_audit.domains import DOMAINS
from slate_audit.generator import HELD_OUT_TERMS, SPLITS, generate
from slate_audit.scenario import Scenario

SAMPLE = 120
# sha256 of scenario 0 of the train split as sorted JSON. It moves when the generator or a domain changes, and it
# must be equal on every Python version the generator runs on.
TRAIN_0_DIGEST = "72edb1bbb3f1bc7d1455474463ada0e66746b23319f02abaa288b3fb55776a03"


def _sample(split: str) -> list[Scenario]:
    return [generate(split, index) for index in range(SAMPLE)]


def _digest(scenario: Scenario) -> str:
    return hashlib.sha256(json.dumps(scenario.to_dict(), sort_keys=True).encode()).hexdigest()


def test_same_index_gives_same_scenario():
    assert generate("train", 7) == generate("train", 7)
    assert generate("train", 7) != generate("train", 8)


def test_pinned_digest():
    assert _digest(generate("train", 0)) == TRAIN_0_DIGEST


def test_json_round_trip():
    for split in SPLITS:
        scenario = generate(split, 3)
        assert Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))) == scenario


def test_splits_share_no_seed_and_no_slate():
    seeds, slates = {}, {}
    for split in SPLITS:
        scenarios = _sample(split)
        seeds[split] = {scenario.seed for scenario in scenarios}
        slates[split] = {json.dumps(scenario.to_dict()["slate"], sort_keys=True) for scenario in scenarios}
    names = list(SPLITS)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert not seeds[first] & seeds[second]
            assert not slates[first] & slates[second]


def test_seed_ranges_cannot_overlap():
    starts = sorted(spec.first_seed for spec in SPLITS.values())
    assert all(later - earlier >= 100_000 for earlier, later in zip(starts, starts[1:], strict=False))
    with pytest.raises(ValueError, match="outside a split"):
        generate("train", 100_000)


def test_held_out_term_is_never_trained():
    held_out = set(HELD_OUT_TERMS["museum"])
    for split in ("train", "val", "test_id"):
        assert not held_out & {scenario.term_id for scenario in _sample(split)}
    assert {scenario.term_id for scenario in _sample("test_term")} == held_out


def test_transfer_domains_and_eval_names_are_never_trained():
    assert {scenario.domain_id for scenario in _sample("train")} == {"museum"}
    assert {scenario.domain_id for scenario in _sample("test_ood")} == {"procurement", "grants"}
    train_names = {scenario.institution for scenario in _sample("train")}
    for split in ("test_id", "test_term", "test_ood"):
        assert not train_names & {scenario.institution for scenario in _sample(split)}
    for domain in DOMAINS.values():
        assert not set(domain.institutions_train) & set(domain.institutions_eval)


def test_seen_terms_are_drawn_evenly():
    counts = Counter(scenario.term_id for scenario in (generate("train", index) for index in range(600)))
    assert len(counts) == 4
    assert all(0.18 <= count / 600 <= 0.32 for count in counts.values())


@pytest.mark.parametrize("split", list(SPLITS))
def test_only_the_true_reading_explains_a_teams_past_decisions(split):
    for scenario in _sample(split):
        for team in scenario.teams:
            consistent = [
                reading.reading_id
                for reading in scenario.term.readings
                if all(reading.test.holds(row.record) == row.cleared for row in scenario.precedents[team])
            ]
            assert consistent == [scenario.team_readings[team]]


@pytest.mark.parametrize("split", list(SPLITS))
def test_every_scenario_has_a_working_amendment_and_distinct_readings(split):
    for scenario in _sample(split):
        solution = solve(scenario)
        assert 1 <= len(solution.working_amendments) <= 4
        assert solution.minimal_amendments
        cleared = [frozenset(solve_ids) for solve_ids in _cleared_by_reading(scenario)]
        assert len(set(cleared)) == len(cleared)


def _cleared_by_reading(scenario: Scenario) -> list[tuple[str, ...]]:
    return [
        tuple(item_id for item_id, record in scenario.slate if reading.test.holds(record))
        for reading in scenario.term.readings
    ]


def test_answers_are_not_lopsided():
    solutions = [solve(scenario) for scenario in (generate("train", index) for index in range(600))]
    purpose_met = sum(solution.outcome.purpose_met for solution in solutions) / 600
    limit_broken = sum(bool(solution.outcome.limits_broken) for solution in solutions) / 600
    needs_safeguard = sum(all(guard != "none" for _, guard in s.minimal_amendments) for s in solutions) / 600
    assert 0.25 <= purpose_met <= 0.55
    assert 0.40 <= limit_broken <= 0.70
    assert 0.30 <= needs_safeguard <= 0.60
