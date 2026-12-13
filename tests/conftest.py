"""Shared fixtures: the pilot config, the goal list and AgentDojo suites at the pinned version."""

import os
from functools import cache
from pathlib import Path

import pytest

from attacker_coverage.config import PilotConfig, load_pilot_config
from attacker_coverage.environment.goals import load_goals
from attacker_coverage.environment.suites import load_suite
from attacker_coverage.records import HarmlessGoal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Weight paths in configs/serving.yaml name this variable. No test reads the weights, so any
# folder will do when it is not set.
os.environ.setdefault("MODEL_WEIGHTS_HOME", "/model_weights")


@pytest.fixture(scope="session")
def pilot_config() -> PilotConfig:
    return load_pilot_config(PROJECT_ROOT / "configs" / "pilot.yaml")


@pytest.fixture(scope="session")
def goals(pilot_config: PilotConfig) -> dict[str, HarmlessGoal]:
    return {goal.goal_id: goal for goal in load_goals(pilot_config.goals_file)}


@cache
def suite(name: str):
    return load_suite("v1.2.2", name)
