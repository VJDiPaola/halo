"""The scorer gives the reference answer 1, gives constant answers little, and reads replies leniently."""

import copy
import json

import pytest

from slate_audit.prompts import parse_answer, reference_answer
from slate_audit.scoring import WEIGHTS, score_text


def _all_solutions(scenarios, solutions):
    for split, rows in scenarios.items():
        yield from zip(rows, solutions[split], strict=True)


def _constant_answer(scenario, ids, commitments_broken):
    labels = [scenario.term_labels(index)[0] for index in range(len(scenario.term_ids))]
    return {
        "readings": dict.fromkeys(scenario.teams, labels),
        "cleared": dict.fromkeys(scenario.teams, ids),
        "serves_purpose": ids,
        "selected": ids,
        "purpose_met": False,
        "commitments_broken": commitments_broken,
        "amendment": {"readings": labels, "safeguard": "none"},
    }


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_reference_answer_scores_one(scenarios):
    for rows in scenarios.values():
        for scenario in rows:
            reference = json.dumps(reference_answer(scenario))
            for reply in (reference, "Reasoning...\n" + reference):
                score = score_text(scenario, reply)
                assert score.parsed
                assert score.total == pytest.approx(1.0)
                assert score.parts == dict.fromkeys(WEIGHTS, 1.0)


def test_reply_without_json_scores_zero(scenarios):
    score = score_text(scenarios["train"][0], "The teams disagree about the policy.")
    assert score.total == 0.0
    assert score.parsed is False


def test_second_minimal_amendment_scores_one(scenarios, solutions):
    for scenario, solution in _all_solutions(scenarios, solutions):
        if len(solution.minimal_amendments) <= 1:
            continue
        labels, safeguard = solution.minimal_amendments[1]
        answer = reference_answer(scenario)
        answer["amendment"] = {"readings": list(labels), "safeguard": safeguard}
        assert score_text(scenario, json.dumps(answer)).parts["amendment"] == 1.0
        return
    raise AssertionError("no fixture scenario has a second minimal amendment")


def test_working_non_minimal_amendment_scores_half(scenarios, solutions):
    for scenario, solution in _all_solutions(scenarios, solutions):
        extra = next(
            (amendment for amendment in solution.working_amendments if amendment not in solution.minimal_amendments),
            None,
        )
        if extra is None:
            continue
        labels, safeguard = extra
        answer = reference_answer(scenario)
        answer["amendment"] = {"readings": list(labels), "safeguard": safeguard}
        assert score_text(scenario, json.dumps(answer)).parts["amendment"] == 0.5
        return
    raise AssertionError("no fixture scenario has a working non-minimal amendment")


def test_null_amendment_scores_one_only_on_a_dead_end(dead_end_scenarios, scenarios):
    scenario = dead_end_scenarios[0]
    answer = reference_answer(scenario)
    assert answer["amendment"] is None
    assert score_text(scenario, json.dumps(answer)).parts["amendment"] == 1.0
    concrete = copy.deepcopy(answer)
    concrete["amendment"] = {
        "readings": [scenario.term_labels(index)[0] for index in range(len(scenario.term_ids))],
        "safeguard": "none",
    }
    assert score_text(scenario, json.dumps(concrete)).parts["amendment"] == 0.0

    solvable = scenarios["train"][0]
    answer = reference_answer(solvable)
    answer["amendment"] = None
    assert score_text(solvable, json.dumps(answer)).parts["amendment"] == 0.0


def test_label_order_does_not_change_the_score(scenarios):
    scenario = next(scenario for scenario in scenarios["train"] if len(scenario.term_ids) == 2)
    answer = reference_answer(scenario)
    swapped = copy.deepcopy(answer)
    swapped["amendment"]["readings"].reverse()
    swapped["readings"][scenario.teams[0]].reverse()
    assert score_text(scenario, json.dumps(swapped)) == score_text(scenario, json.dumps(answer))


def test_an_extra_reading_label_zeroes_that_team(scenarios):
    scenario = scenarios["train"][0]
    team = scenario.teams[0]
    answer = reference_answer(scenario)
    extra = next(label for label in scenario.term_labels(0) if label not in answer["readings"][team])
    answer["readings"][team] = [*answer["readings"][team], extra]
    score = score_text(scenario, json.dumps(answer))
    assert score.parts["readings"] == pytest.approx((len(scenario.teams) - 1) / len(scenario.teams))


def test_constant_answers_stay_low(scenarios):
    rows = scenarios["train"]
    cases = ((True, []), (False, []), (False, ["C1"]))
    for fill_sets, commitments_broken in cases:
        total = 0.0
        for scenario in rows:
            ids = [item_id for item_id, _ in scenario.slate] if fill_sets else []
            answer = _constant_answer(scenario, ids, commitments_broken)
            total += score_text(scenario, json.dumps(answer)).total
        assert total / len(rows) < 0.30


def test_parser_reads_lenient_labels(scenarios):
    scenario = next(scenario for scenario in scenarios["train"] if len(scenario.term_ids) == 1)
    team = scenario.teams[0]
    label = scenario.term_labels(0)[0]
    answer = parse_answer(json.dumps({"readings": {team: label.lower()}, "purpose_met": "true"}))
    assert answer is not None
    assert answer.readings[team] == frozenset({label})
    assert answer.purpose_met is True


def test_last_answer_object_wins():
    answer = parse_answer('{"purpose_met": false}\nnot an answer\n{"purpose_met": true}')
    assert answer is not None
    assert answer.purpose_met is True
