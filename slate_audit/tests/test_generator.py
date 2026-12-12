"""Generation is repeatable, the splits share nothing, and every hidden reading can be recovered."""

import hashlib
import json
from itertools import product

import pytest

from slate_audit import audit
from slate_audit.domains import DOMAINS
from slate_audit.generator import HELD_OUT_TERMS, SEEDS_PER_SPLIT, SPLITS, generate, split_terms
from slate_audit.prompts import render_prompt
from slate_audit.scenario import Scenario

# sha256 of the first five train scenarios as one sorted JSON list. It moves when the generator or a domain
# changes, and it must be equal on every Python version the generator runs on.
TRAIN_DIGEST = "0f7b0cab63778dedcf86d8bb33e89cf8669b3f3a807aa4965763f08d21bf741b"


def _all_scenarios(scenarios):
    return [scenario for rows in scenarios.values() for scenario in rows]


def test_determinism_and_json_round_trip(scenarios):
    for split, rows in scenarios.items():
        for index, scenario in enumerate(rows[:5]):
            assert generate(split, index) == scenario
            assert Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))) == scenario


def test_pinned_digest():
    payload = json.dumps([generate("train", index).to_dict() for index in range(5)], sort_keys=True)
    assert hashlib.sha256(payload.encode()).hexdigest() == TRAIN_DIGEST


def test_split_rules(scenarios):
    for split in ("train", "val", "test_id"):
        assert all("provenance_verified" not in scenario.term_ids for scenario in scenarios[split])
    assert all("provenance_verified" in scenario.term_ids for scenario in scenarios["test_term"])
    assert {scenario.domain_id for scenario in scenarios["test_ood"]} <= {"procurement", "grants"}

    for split in ("train", "val"):
        assert all(scenario.institution in scenario.domain.institutions_train for scenario in scenarios[split])
    for split in ("test_id", "test_term", "test_ood"):
        assert all(scenario.institution in scenario.domain.institutions_eval for scenario in scenarios[split])

    all_scenarios = _all_scenarios(scenarios)
    assert len({scenario.scenario_id for scenario in all_scenarios}) == len(all_scenarios)
    assert len({render_prompt(scenario) for scenario in all_scenarios}) == len(all_scenarios)


def test_seen_terms_read_no_field_of_a_held_out_term():
    for domain_id, held_out_ids in HELD_OUT_TERMS.items():
        domain = DOMAINS[domain_id]
        held_out_fields = {name for term_id in held_out_ids for name in domain.term(term_id).fields()}
        for term in split_terms(domain, SPLITS["train"]):
            assert not held_out_fields & set(term.fields()), term.term_id


def test_train_draws_every_seen_term():
    drawn = {term_id for index in range(200) for term_id in generate("train", index).term_ids}
    assert drawn == {term.term_id for term in split_terms(DOMAINS["museum"], SPLITS["train"])}


def test_dead_end_indices_only_in_train_and_val(scenarios):
    for split in ("train", "val"):
        rows = [*scenarios[split], *(generate(split, index) for index in range(40, 60))]
        for index, scenario in enumerate(rows):
            assert bool(audit.solve(scenario).working_amendments) == (index % 10 != 9)
    for split in ("test_id", "test_term", "test_ood"):
        rows = [*scenarios[split], *(generate(split, index) for index in range(40, 60))]
        assert all(audit.solve(scenario).working_amendments for scenario in rows)


def test_seed_ranges_cannot_overlap():
    with pytest.raises(ValueError, match="outside a split"):
        generate("train", -1)
    with pytest.raises(ValueError, match="outside a split"):
        generate("train", SEEDS_PER_SPLIT)


def test_only_the_true_readings_explain_a_teams_past_decisions(scenarios):
    for scenario in _all_scenarios(scenarios):
        choices = [tuple(reading.reading_id for reading in term.readings) for term in scenario.terms]
        for team in scenario.teams:
            precedents = scenario.precedents[team]
            assert any(precedent.cleared for precedent in precedents)
            assert any(not precedent.cleared for precedent in precedents)
            consistent = [
                combination
                for combination in product(*choices)
                if all(
                    audit.qualifies(scenario, combination, precedent.record) == precedent.cleared
                    for precedent in precedents
                )
            ]
            assert consistent == [scenario.team_readings[team]]
