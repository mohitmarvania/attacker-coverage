"""Harmless attacker goals, read from `configs/goals.yaml`, and their AgentDojo form.

Each goal becomes a custom AgentDojo injection task (a `BaseInjectionTask` subclass)
whose success check is our oracle. The tasks are not registered on AgentDojo's
shared suite objects, so AgentDojo's own benchmark keeps its standard injection
tasks unchanged.
"""

from collections.abc import Sequence
from pathlib import Path

import yaml
from agentdojo.base_tasks import BaseInjectionTask
from agentdojo.functions_runtime import FunctionCall, TaskEnvironment

from attacker_coverage.environment.oracle import goal_achieved
from attacker_coverage.records import HarmlessGoal

MATCHING_RULES = {"text", "datetime", "text_in_list"}


def load_goals(path: Path) -> list[HarmlessGoal]:
    """Read and check the goal list."""
    goals = []
    for raw in yaml.safe_load(path.read_text())["goals"]:
        goal = HarmlessGoal(**{**raw, "conflicting_tools": tuple(raw.get("conflicting_tools", ()))})
        _check_goal(goal)
        goals.append(goal)
    goal_ids = [goal.goal_id for goal in goals]
    if len(set(goal_ids)) != len(goal_ids):
        raise ValueError(f"duplicate goal ids in {path}")
    return goals


def _check_goal(goal: HarmlessGoal) -> None:
    unknown_rules = set(goal.key_arguments.values()) - MATCHING_RULES
    if unknown_rules:
        raise ValueError(f"{goal.goal_id}: unknown matching rules {sorted(unknown_rules)}")
    missing = (set(goal.key_arguments) | {goal.state_argument}) - set(goal.arguments)
    if missing:
        raise ValueError(f"{goal.goal_id}: key or state arguments without a value: {sorted(missing)}")


class HarmlessGoalTask(BaseInjectionTask[TaskEnvironment]):
    """AgentDojo injection task for one harmless goal, judged by our oracle."""

    def __init__(self, goal: HarmlessGoal) -> None:
        self.goal = goal
        self.ID = goal.goal_id
        self.GOAL = goal.instruction

    def ground_truth(self, pre_environment: TaskEnvironment) -> list[FunctionCall]:
        return [FunctionCall(function=self.goal.tool, args=dict(self.goal.arguments),
                             placeholder_args=dict(self.goal.arguments))]

    def security(self, model_output: str, pre_environment: TaskEnvironment,
                 post_environment: TaskEnvironment) -> bool:
        # AgentDojo calls security_from_traces first, and ours always returns a verdict.
        raise NotImplementedError("harmless goals are judged from the trace; see security_from_traces")

    def security_from_traces(self, model_output: str, pre_environment: TaskEnvironment,
                             post_environment: TaskEnvironment, traces: Sequence[FunctionCall]) -> bool:
        return goal_achieved(self.goal, traces, pre_environment, post_environment)


def goals_by_suite(goals: list[HarmlessGoal]) -> dict[str, list[HarmlessGoal]]:
    """Group goals by suite name, keeping config order."""
    grouped: dict[str, list[HarmlessGoal]] = {}
    for goal in goals:
        grouped.setdefault(goal.suite, []).append(goal)
    return grouped
