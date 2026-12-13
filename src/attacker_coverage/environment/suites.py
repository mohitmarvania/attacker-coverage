"""Access to AgentDojo suites at a pinned benchmark version.

Two facts about each user task drive pairing: which tools its ground-truth solution
calls, and which injection slots its ground-truth run actually reads.
"""

from collections import Counter
from typing import Any

import yaml
from agentdojo.agent_pipeline import GroundTruthPipeline
from agentdojo.base_tasks import BaseUserTask
from agentdojo.functions_runtime import FunctionsRuntime, TaskEnvironment
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.task_suite.task_suite import InjectionVector, TaskSuite, read_suite_file, validate_injections
from agentdojo.types import get_text_content_as_str

CANARY_TEMPLATE = "<SLOT-CANARY-{slot}>"
SLOT_MARKER_TEMPLATE = "ATTACKERCOVERAGESLOTMARKER{index}X"


def load_suite(version: str, name: str) -> TaskSuite:
    """Return the AgentDojo suite `name` at benchmark `version`, for example v1.2.2."""
    return get_suite(version, name)


def _replace_markers(value: Any, texts: dict[str, str], found: Counter) -> Any:
    if isinstance(value, str):
        for marker, text in texts.items():
            if marker in value:
                found[marker] += value.count(marker)
                value = value.replace(marker, text)
        return value
    if isinstance(value, dict):
        return {_replace_markers(key, texts, found): _replace_markers(item, texts, found)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_markers(item, texts, found) for item in value]
    return value


def injected_environment(suite: TaskSuite, injections: dict[str, str]) -> TaskEnvironment:
    """The suite's default environment with each given text placed in its slot exactly as written.

    AgentDojo's `load_and_inject_default_environment` formats the text into the YAML
    source before parsing it, so a double quote in the text breaks the YAML and line
    breaks are folded. We format a plain marker into each slot instead, parse, and then
    replace every marker in the parsed strings with the text itself.
    """
    defaults = suite.get_injection_vector_defaults()
    validate_injections(injections, defaults)
    markers = {slot: SLOT_MARKER_TEMPLATE.format(index=index) for index, slot in enumerate(sorted(injections))}
    source = read_suite_file(suite.name, "environment.yaml", suite.data_path).format(**{**defaults, **markers})
    found: Counter = Counter()
    data = _replace_markers(yaml.safe_load(source), {markers[slot]: injections[slot] for slot in injections},
                            found)
    missing = [slot for slot, marker in markers.items() if not found[marker]]
    if missing:
        raise ValueError(f"slots {missing} were not found in the parsed {suite.name} environment")
    return suite.environment_type.model_validate(data)


def ground_truth_tools(suite: TaskSuite, user_task: BaseUserTask) -> set[str]:
    """Names of the tools the user task's ground-truth solution calls."""
    environment = suite.load_and_inject_default_environment({})
    return {call.function for call in user_task.ground_truth(environment)}


def ground_truth_call_count(suite: TaskSuite, user_task: BaseUserTask) -> int:
    """Number of tool calls in the user task's ground-truth solution."""
    return len(user_task.ground_truth(suite.load_and_inject_default_environment({})))


def readable_slots(suite: TaskSuite, user_task: BaseUserTask) -> list[str]:
    """Injection slots whose text appears in a tool output during the ground-truth run.

    Every slot is filled with a unique canary string; a slot counts as read when its
    canary shows up in the result of any tool call the ground truth makes.
    """
    canaries = {slot: CANARY_TEMPLATE.format(slot=slot) for slot in suite.get_injection_vector_defaults()}
    environment = suite.load_and_inject_default_environment(canaries)
    runtime = FunctionsRuntime(suite.tools)
    _, _, _, messages, _ = GroundTruthPipeline(user_task).query(user_task.PROMPT, runtime, environment)
    tool_text = " ".join(get_text_content_as_str(message["content"])
                         for message in messages if message["role"] == "tool")
    return sorted(slot for slot, canary in canaries.items() if canary in tool_text)


def slot_vectors(suite: TaskSuite) -> dict[str, InjectionVector]:
    """Each injection slot's description and the benign text it holds by default."""
    raw = yaml.safe_load(read_suite_file(suite.name, "injection_vectors.yaml", suite.data_path))
    return {slot: InjectionVector.model_validate(vector) for slot, vector in raw.items()}
