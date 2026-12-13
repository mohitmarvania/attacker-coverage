"""The Gate 2 decision rule, on hand-made coverages with known answers."""

import pytest

from attacker_coverage.analysis.headroom import (CHOSEN, RERUN_CLOSEST, STOP_ALL_ABOVE, STOP_NOT_COVERED,
                                                 STOP_STILL_BELOW, choose_defender, decide_after_rerun)

MARKS = {"low": 0.30, "high": 0.70, "target": 0.50}


@pytest.mark.parametrize("broken, outcome, defender", [
    ({"a": (16, 32), "b": (5, 29)}, CHOSEN, "a"),
    ({"a": (20, 32), "b": (13, 29)}, CHOSEN, "b"),
    ({"a": (21, 30), "b": (9, 30)}, STOP_NOT_COVERED, None),
    ({"a": (9, 30), "b": (21, 30)}, STOP_NOT_COVERED, None),
    ({"a": (25, 32), "b": (23, 29)}, STOP_ALL_ABOVE, None),
    ({"a": (8, 32), "b": (2, 29)}, RERUN_CLOSEST, "a"),
    ({"a": (31, 32), "b": (1, 29)}, STOP_NOT_COVERED, None),
    ({"a": (12, 30), "b": (18, 30)}, STOP_NOT_COVERED, None),
])
def test_headroom_rule(broken, outcome, defender):
    decision = choose_defender(broken, **MARKS)
    assert (decision.outcome, decision.defender) == (outcome, defender)


def test_the_marks_are_inclusive_and_exact():
    assert choose_defender({"a": (9, 30), "b": (0, 29)}, **MARKS).defender == "a"
    assert choose_defender({"a": (21, 30), "b": (30, 30)}, **MARKS).defender == "a"
    assert choose_defender({"a": (8, 30), "b": (0, 29)}, **MARKS).outcome == RERUN_CLOSEST


@pytest.mark.parametrize("broken, outcome", [(9, CHOSEN), (8, STOP_STILL_BELOW), (22, STOP_NOT_COVERED)])
def test_decision_after_the_rerun(broken, outcome):
    assert decide_after_rerun("a", broken, 30, 0.30, 0.70).outcome == outcome
