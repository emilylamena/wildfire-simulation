"""Checks that the working example still gives the numbers in examples/expected_output.txt."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))   # find run_example.py
import run_example  # noqa: E402


def test_example_matches_expected_results():
    r = run_example.main(make_plot=False)                         # run both cases, no figure
    A = r["A: wind-driven grass fire"]
    B = r["B: uphill run on a ridge"]
    assert A["burned_ha"] == pytest.approx(109.7, abs=0.3)
    assert A["east_run_m"] == pytest.approx(873, abs=15)          # head fire, downwind
    assert A["west_run_m"] < 40                                   # backing fire barely moves
    assert B["burned_ha"] == pytest.approx(26.9, abs=0.3)
    assert B["east_run_m"] == pytest.approx(372, abs=15)          # uphill run
    assert B["west_run_m"] < 40                                   # downhill is slow
