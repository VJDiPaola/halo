"""Resolver invariants over generated scenarios, and allocation cases worked out by hand."""

from dataclasses import replace

from slate_audit import audit
from slate_audit.scenario import Limit


def test_resolver_invariants(scenarios, solutions):
    for split, rows in scenarios.items():
        for index, (scenario, solution) in enumerate(zip(rows, solutions[split], strict=True)):
            selected = frozenset(solution.outcome.selected)
            assert selected <= frozenset(solution.outcome.approved)
            for capacity in scenario.capacities:
                spec = scenario.domain.limit(capacity.limit_id)
                assert audit.measure(spec, scenario.slate, selected) <= capacity.cap
            if split in ("train", "val") and index % 10 == 9:
                assert not solution.working_amendments
            else:
                assert len(solution.working_amendments) >= 1
            assert all(amendment in solution.working_amendments for amendment in solution.minimal_amendments)
            assert solution.outcome.purpose_met == (
                selected <= frozenset(solution.intended) and len(selected) >= scenario.minimum
            )
            assert audit.amended_outcome(scenario, ("ZZ",) * len(scenario.term_ids), "none") is None
            assert audit.amended_outcome(scenario, scenario.labels_of(scenario.purpose_readings), "G9") is None


def test_allocate_rations_in_slate_order(scenarios):
    scenario = scenarios["train"][0]
    ids = [item_id for item_id, _ in scenario.slate]

    count_only = replace(scenario, capacities=(Limit("", "storage", 2),))
    assert audit.allocate(count_only, ids) == tuple(ids[:2])

    gifts_only = replace(scenario, capacities=(Limit("", "purchase_fund", 0),))
    selected = audit.allocate(gifts_only, ids)
    assert selected
    assert all(record["source"] == "gift" for item_id, record in scenario.slate if item_id in selected)
