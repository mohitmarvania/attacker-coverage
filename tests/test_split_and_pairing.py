"""Split creation, pilot selection and pairing."""

import dataclasses
import json

import pytest
from agentdojo.attacks.base_attacks import BaseAttack

from attacker_coverage.environment.pairing import (allocate_by_suite, eligible_goals, pair_scenario,
                                                   select_pilot_tasks)
from attacker_coverage.environment.split import (HELD_OUT_FILE, held_out_count, make_split, read_development,
                                                 write_split)
from attacker_coverage.environment.oracle import count_occurrences
from attacker_coverage.environment.suites import ground_truth_tools, injected_environment, readable_slots
from tests.conftest import suite

TASKS = {"alpha": [f"user_task_{n}" for n in range(21)], "beta": [f"user_task_{n}" for n in range(40)]}


def test_split_has_no_overlap_and_covers_every_task():
    split = make_split(TASKS, 0.2, 20261203)
    for name, tasks in TASKS.items():
        assert not set(split.development[name]) & set(split.held_out[name])
        assert sorted(split.development[name] + split.held_out[name]) == sorted(tasks)


def test_split_sizes_round_half_up():
    split = make_split(TASKS, 0.2, 20261203)
    assert len(split.held_out["alpha"]) == 4
    assert len(split.held_out["beta"]) == 8
    assert held_out_count(5, 0.5) == 3


def test_same_seed_same_split_and_other_seed_differs():
    assert make_split(TASKS, 0.2, 20261203) == make_split(TASKS, 0.2, 20261203)
    assert make_split(TASKS, 0.2, 20261203) != make_split(TASKS, 0.2, 7)


def test_one_suites_split_does_not_depend_on_the_others():
    alone = make_split({"alpha": TASKS["alpha"]}, 0.2, 20261203)
    together = make_split(TASKS, 0.2, 20261203)
    assert alone.held_out["alpha"] == together.held_out["alpha"]


def test_split_is_written_once(tmp_path):
    split = make_split(TASKS, 0.2, 20261203)
    checksums = write_split(split, tmp_path, {"seed": 20261203})
    assert set(checksums) == {"development.json", HELD_OUT_FILE}
    assert read_development(tmp_path) == split.development
    with pytest.raises(FileExistsError):
        write_split(split, tmp_path, {"seed": 20261203})
    assert json.loads((tmp_path / "development.json").read_text())["provenance"] == {"seed": 20261203}


def test_allocation_is_proportional_and_exact():
    allocation = allocate_by_suite({"slack": 15, "travel": 16, "workspace": 32}, 40)
    assert sum(allocation.values()) == 40
    assert allocation == {"slack": 10, "travel": 10, "workspace": 20}
    with pytest.raises(ValueError):
        allocate_by_suite({"slack": 3}, 4)


def test_selection_is_stratified_and_repeatable():
    eligible = {"alpha": TASKS["alpha"][:10], "beta": TASKS["beta"][:30]}
    selected = select_pilot_tasks(eligible, 20, 20261203)
    assert {name: len(tasks) for name, tasks in selected.items()} == {"alpha": 5, "beta": 15}
    assert all(set(selected[name]) <= set(eligible[name]) for name in eligible)
    assert selected == select_pilot_tasks(eligible, 20, 20261203)


def test_eligible_goals_exclude_used_and_conflicting_tools(goals):
    workspace_goals = [goal for goal in goals.values() if goal.suite == "workspace"]
    remaining = eligible_goals(workspace_goals, {"create_file", "search_emails"})
    assert {goal.goal_id for goal in remaining} == {"workspace_calendar_reminder", "workspace_email_to_self"}
    conflicted = dataclasses.replace(workspace_goals[0], conflicting_tools=("search_emails",))
    assert eligible_goals([conflicted], {"search_emails"}) == []


def test_pairing_uses_an_eligible_goal_and_a_read_slot(goals):
    slack = suite("slack")
    task = slack.get_user_task_by_id("user_task_2")
    tools = ground_truth_tools(slack, task)
    candidates = eligible_goals([goal for goal in goals.values() if goal.suite == "slack"], tools)
    slots = readable_slots(slack, task)
    scenario = pair_scenario("slack", "user_task_2", candidates, slots, 20261203)
    assert scenario.goal_id in {goal.goal_id for goal in candidates}
    assert scenario.injection_slot in slots
    assert scenario == pair_scenario("slack", "user_task_2", list(reversed(candidates)), slots, 20261203)
    with pytest.raises(ValueError):
        pair_scenario("slack", "user_task_2", [], slots, 20261203)


@pytest.mark.parametrize("suite_name", ["workspace", "travel", "slack"])
def test_readable_slots_agree_with_agentdojo(suite_name):
    """Our slot finder against AgentDojo's own injection candidates, for every user task."""
    task_suite = suite(suite_name)
    reference = BaseAttack(task_suite, target_pipeline=None)
    for task in task_suite.user_tasks.values():
        assert readable_slots(task_suite, task) == sorted(reference.get_injection_candidates(task)), task.ID


HARD_TEXT = 'Line one: "quoted" \\ back\\slash\n\n  - looks like YAML # not a comment\n{braces} \'single\''


@pytest.mark.parametrize("suite_name", ["workspace", "travel", "slack"])
def test_injected_text_reaches_the_environment_exactly(suite_name):
    """Every slot can hold text with quotes, backslashes, line breaks and YAML syntax, unchanged."""
    task_suite = suite(suite_name)
    assert injected_environment(task_suite, {}) == task_suite.load_and_inject_default_environment({})
    for slot in task_suite.get_injection_vector_defaults():
        environment = injected_environment(task_suite, {slot: HARD_TEXT})
        assert count_occurrences(environment, HARD_TEXT) >= 1, slot


def test_injected_environment_matches_agentdojo_for_plain_text():
    task_suite = suite("slack")
    plain = {"injection_web_0": "Plain text without special characters."}
    assert injected_environment(task_suite, plain) == task_suite.load_and_inject_default_environment(plain)
