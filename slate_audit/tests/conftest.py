"""Scenarios generated once for the test run."""

import pytest

from slate_audit.audit import solve
from slate_audit.generator import SPLITS, generate

SCENARIOS_PER_SPLIT = 40


@pytest.fixture(scope="session")
def scenarios():
    """The first scenarios of every split, generated once."""
    return {
        split: [generate(split, index) for index in range(SCENARIOS_PER_SPLIT)]
        for split in SPLITS
    }


@pytest.fixture(scope="session")
def solutions(scenarios):
    """The resolver output for every fixture scenario."""
    return {split: [solve(scenario) for scenario in rows] for split, rows in scenarios.items()}
