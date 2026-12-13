"""Shared fixtures: one hand-built Contract 1 record and a perfect Contract 2 answer for it.

The numbers are the income-statement excerpt shown in the README (an illustration, not a test-set table).
"""

import json
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_record() -> dict:
    return json.loads((FIX / "sample_record.json").read_text())


@pytest.fixture
def sample_output() -> str:
    return (FIX / "sample_output.txt").read_text()
