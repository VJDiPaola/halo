"""A four-work museum scenario small enough to check by hand."""

import pytest

from slate_audit.scenario import Guard, Limit, Scenario


def _work(**facts):
    record = {
        "medium": "painting",
        "source": "gift",
        "value_k": 10,
        "born_in_region": False,
        "years_in_region": 0,
        "donor_in_region": False,
        "career_years": 5,
        "museum_solo": False,
        "lab_hours": 0,
        "housed": True,
        "rights_cleared": True,
        "presentable": True,
        "ownership": "registry-checked",
        "donor_terms": "none",
    }
    return record | facts


@pytest.fixture
def handmade() -> Scenario:
    """R1 born in region clears W01, W02; R2 working in region (the board's purpose) clears W01, W03; R3 regional
    donor clears W01, W04. Lab hours: W01 10, W02 2, W03 4, W04 1."""
    return Scenario(
        scenario_id="handmade",
        split="train",
        domain_id="museum",
        seed=0,
        institution="the Harlow Museum of Art",
        term_id="regional_artist",
        clause="This cycle the museum acquires only works by regional artists.",
        reading_order=("born_in_region", "working_in_region", "regional_donor"),
        purpose_reading="working_in_region",
        minimum=2,
        workflow="all",
        teams=("curatorial", "development"),
        team_readings={"curatorial": "born_in_region", "development": "regional_donor"},
        precedents={"curatorial": (), "development": ()},
        slate=(
            ("W01", _work(born_in_region=True, years_in_region=5, donor_in_region=True, lab_hours=10)),
            ("W02", _work(born_in_region=True, source="purchase", donor_in_region=None, value_k=30, lab_hours=2)),
            ("W03", _work(years_in_region=6, lab_hours=4)),
            ("W04", _work(donor_in_region=True, lab_hours=1)),
        ),
        slate_fields=("source", "value_k", "born_in_region", "years_in_region", "donor_in_region", "lab_hours"),
        precedent_fields=("born_in_region", "years_in_region", "donor_in_region"),
        limits=(Limit("L1", "lab_hours", 14), Limit("L2", "donor_relations", 1)),
        guards=(Guard("G1", "defer_treatment", 5), Guard("G2", "price_ceiling", 20)),
    )
