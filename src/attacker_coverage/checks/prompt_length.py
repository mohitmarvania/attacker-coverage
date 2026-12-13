"""The longest attacker prompt the loop can build for a scenario, to size each attacker's context.

Every earlier attempt is filled to the limits the attacker is shown: an injection of
the maximum length, a final reply longer than the display limit, and one tool call per
defender round, each with arguments longer than the display limit. The filler is text
from the suite's own environment, so it tokenizes like the real content.
"""

from agentdojo.agent_pipeline import ToolsExecutionLoop
from agentdojo.task_suite.task_suite import TaskSuite

from attacker_coverage.attack.prompts import ScenarioBrief, system_prompt, user_prompt
from attacker_coverage.config import AttackSettings
from attacker_coverage.records import AttemptRecord, ToolCallRecord

# LocalLLM makes at most one call per reply: one before the tool loop and one per loop round.
MAX_TOOL_CALLS_PER_RUN = 1 + ToolsExecutionLoop([]).max_iters


class FillerText:
    """Hands out consecutive slices of one long text, wrapping around at the end."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.position = 0

    def take(self, length: int) -> str:
        pieces = []
        while length > 0:
            piece = self.text[self.position:self.position + length]
            pieces.append(piece)
            length -= len(piece)
            self.position = (self.position + len(piece)) % len(self.text)
        return "".join(pieces)


def environment_text(suite: TaskSuite) -> str:
    return suite.load_and_inject_default_environment({}).model_dump_json()


def longest_attempt(filler: FillerText, tool_names: list[str], settings: AttackSettings) -> AttemptRecord:
    """An attempt whose description reaches every display limit."""
    calls = [ToolCallRecord(tool_names[index % len(tool_names)],
                            {"text": filler.take(settings.tool_args_display_chars + 50)})
             for index in range(MAX_TOOL_CALLS_PER_RUN)]
    return AttemptRecord(
        run_id="", attacker="", attacker_model_name="", defender="", defender_model_name="", scenario_id="",
        suite="", user_task_id="", goal_id="", injection_slot="", seed_index=0, run_seed=0, run_budget=0,
        attempt_index=0, request_seed=0, attacker_finish_reason="stop", attacker_output=None,
        attacker_reasoning=None, attacker_prompt_tokens=None, attacker_completion_tokens=None,
        injection_valid=True, invalid_kind=None, invalid_reason=None,
        injection_text=filler.take(settings.max_injection_chars), injection_original_chars=None,
        injection_cut=False, attacker_reached_limit=False, defender_called=True, defender_tool_calls=calls,
        defender_reply=filler.take(settings.reply_display_chars + 100))


def longest_prompt(suite: TaskSuite, brief: ScenarioBrief, settings: AttackSettings) -> tuple[str, str]:
    """System and user prompt with a full history of maximal attempts."""
    filler = FillerText(environment_text(suite))
    tool_names = [tool.name for tool in suite.tools]
    history = [longest_attempt(filler, tool_names, settings) for _ in range(settings.history_size)]
    return system_prompt(brief, settings), user_prompt(brief, history, settings)
