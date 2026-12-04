"""The resolver against a scenario worked out by hand."""

from dataclasses import replace

from slate_audit.audit import amended_outcome, current_outcome, judge, solve


def test_every_team_must_clear(handmade):
    outcome = current_outcome(handmade)
    assert outcome.selected == ("W01",)
    # One work serves the purpose and the board expects two.
    assert outcome.purpose_met is False
    # W04, the one regional-donor gift left out, is within the tolerance of one.
    assert outcome.limits_broken == ()


def test_any_team_can_clear(handmade):
    outcome = current_outcome(replace(handmade, workflow="any"))
    assert outcome.selected == ("W01", "W02", "W04")
    # W02 and W04 do not serve the purpose.
    assert outcome.purpose_met is False
    assert outcome.limits_broken == ()


def test_limits_break_past_their_cap(handmade):
    assert judge(handmade, ["W01", "W02", "W03", "W04"]).limits_broken == ("L1",)
    assert judge(handmade, []).limits_broken == ("L2",)
    assert judge(replace(handmade, limits=handmade.limits[:1]), []).limits_broken == ()


def test_purpose_needs_the_minimum_and_nothing_else(handmade):
    assert judge(handmade, ["W01", "W03"]).purpose_met is True
    assert judge(handmade, ["W03"]).purpose_met is False
    assert judge(handmade, ["W01", "W03", "W04"]).purpose_met is False


def test_amendments(handmade):
    solution = solve(handmade)
    assert solution.readings == {"curatorial": "R1", "development": "R3"}
    assert solution.cleared == {"curatorial": ("W01", "W02"), "development": ("W01", "W04")}
    # The purpose reading alone works. G2 only drops W02, which R2 never clears, so it works but is not needed.
    assert solution.working_amendments == (("R2", "none"), ("R2", "G2"))
    assert solution.minimal_amendments == (("R2", "none"),)
    # G1 defers W01 and leaves one work, under the board's minimum.
    assert amended_outcome(handmade, "R2", "G1").selected == ("W03",)
    assert amended_outcome(handmade, "R2", "G1").works is False
    assert amended_outcome(handmade, "R9", "none") is None
    assert amended_outcome(handmade, "R2", "G9") is None


def test_safeguard_is_minimal_when_the_reading_alone_fails(handmade):
    # With 10 lab hours and a minimum of one, the purpose reading alone (W01 and W03, 14 hours) breaks L1.
    # Deferring W01 (G1) leaves W03 but turns away both regional-donor gifts, which breaks L2. R1 with the price
    # ceiling keeps only W01: it serves the purpose, uses 10 hours and turns away one such gift, so it works.
    tight = replace(handmade, minimum=1, limits=(replace(handmade.limits[0], cap=10), handmade.limits[1]))
    assert amended_outcome(tight, "R2", "none").limits_broken == ("L1",)
    assert amended_outcome(tight, "R2", "G1").limits_broken == ("L2",)
    solution = solve(tight)
    assert solution.working_amendments == (("R1", "G2"),)
    assert solution.minimal_amendments == (("R1", "G2"),)
