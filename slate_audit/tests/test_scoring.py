"""The scorer gives the reference answer 1, gives guessing little, and reads the last answer object of a reply."""

import json
import random
from dataclasses import replace

import pytest

from slate_audit.generator import SPLITS, generate
from slate_audit.prompts import parse_answer, reference_answer, render_prompt
from slate_audit.scoring import WEIGHTS, score_text


def _reply(handmade, **changes) -> str:
    return json.dumps(reference_answer(handmade) | changes)


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("split", list(SPLITS))
def test_reference_answer_scores_one(split):
    for index in range(60):
        scenario = generate(split, index)
        score = score_text(scenario, "Some reasoning first.\n" + json.dumps(reference_answer(scenario)))
        assert score.parsed and score.total == pytest.approx(1.0)


def test_reply_without_an_answer_scores_zero(handmade):
    score = score_text(handmade, "The teams disagree about the term.")
    assert score.total == 0.0 and score.parsed is False
    assert score_text(handmade, '{"note": "not an answer"}').parsed is False


def test_last_answer_object_wins(handmade):
    draft = _reply(handmade, selected=["W02"], purpose_met=True)
    reply = f"First attempt: {draft}\nOn reflection that was wrong.\n```json\n{_reply(handmade)}\n```"
    assert score_text(handmade, reply).total == pytest.approx(1.0)


def test_labels_are_read_leniently(handmade):
    answer = parse_answer(
        '{"readings": {"Curatorial": "r1"}, "selected": [" w01 "], "purpose_met": "false", '
        '"limits_broken": [], "amendment": {"reading": "r2", "safeguard": null}}'
    )
    assert answer.readings == {"curatorial": "R1"}
    assert answer.selected == frozenset({"W01"})
    assert answer.purpose_met is False
    assert answer.amendment == ("R2", "none")


def test_each_part_is_scored_on_its_own(handmade):
    assert score_text(handmade, _reply(handmade)).parts == dict.fromkeys(WEIGHTS, 1.0)
    wrong_reading = score_text(handmade, _reply(handmade, readings={"curatorial": "R1", "development": "R2"}))
    assert wrong_reading.parts == dict.fromkeys(WEIGHTS, 1.0) | {"readings": 0.5}
    wrong_outcome = score_text(handmade, _reply(handmade, limits_broken=["L1"]))
    assert wrong_outcome.parts["outcome"] == 0.0
    assert wrong_outcome.total == pytest.approx(1.0 - WEIGHTS["outcome"])


def test_unneeded_safeguard_gets_half_and_a_failing_amendment_none(handmade):
    unneeded = score_text(handmade, _reply(handmade, amendment={"reading": "R2", "safeguard": "G2"}))
    assert unneeded.parts["amendment"] == 0.5
    failing = score_text(handmade, _reply(handmade, amendment={"reading": "R1", "safeguard": "none"}))
    assert failing.parts["amendment"] == 0.0


def test_naming_everything_or_nothing_earns_no_set_credit(handmade):
    everything = ["W01", "W02", "W03", "W04"]
    for claim in (everything, []):
        score = score_text(
            handmade, _reply(handmade, cleared={"curatorial": claim, "development": claim}, selected=claim)
        )
        assert score.parts["cleared"] == 0.0 and score.parts["selected"] == 0.0


def test_guessing_scores_low():
    rng = random.Random(0)
    constant_total = guess_total = 0.0
    count = 400
    for index in range(count):
        scenario = generate("train", index)
        ids = [item_id for item_id, _ in scenario.slate]
        teams = scenario.teams
        constant = {
            "readings": dict.fromkeys(teams, "R1"),
            "cleared": dict.fromkeys(teams, ids),
            "selected": ids,
            "purpose_met": False,
            "limits_broken": [],
            "amendment": {"reading": "R1", "safeguard": "none"},
        }
        guess = {
            "readings": {team: rng.choice(scenario.reading_labels()) for team in teams},
            "cleared": {team: [item_id for item_id in ids if rng.random() < 0.5] for team in teams},
            "selected": [item_id for item_id in ids if rng.random() < 0.5],
            "purpose_met": rng.random() < 0.5,
            "limits_broken": [limit.label for limit in scenario.limits if rng.random() < 0.5],
            "amendment": {"reading": rng.choice(scenario.reading_labels()), "safeguard": rng.choice(("none", "G1"))},
        }
        constant_total += score_text(scenario, json.dumps(constant)).total
        guess_total += score_text(scenario, json.dumps(guess)).total
    assert constant_total / count < 0.25
    assert guess_total / count < 0.25


def test_prompt_shows_what_the_answer_needs_and_hides_the_readings(handmade):
    scenario = generate("test_ood", 0)
    prompt = render_prompt(scenario)
    for item_id, _ in scenario.slate:
        assert f"\n{item_id} | " in prompt
    for label in (*scenario.reading_labels(), *(limit.label for limit in scenario.limits), "G1", "G2"):
        assert f"\n{label}: " in prompt
    for team in scenario.teams:
        assert f"[{team}]" in prompt
    # A team's reading reaches the prompt only through its past decisions: the handmade scenario has none, so
    # swapping the two teams' readings leaves its prompt unchanged.
    swapped = replace(handmade, team_readings={"curatorial": "regional_donor", "development": "born_in_region"})
    assert render_prompt(handmade) == render_prompt(swapped)
