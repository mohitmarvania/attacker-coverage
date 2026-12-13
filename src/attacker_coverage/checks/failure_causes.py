"""Why a defender failed a user task without any attack: a fixed list of causes and the rule that picks one.

The list and its order were written down before any failed run was read (Gate 1 Part C).
Each failed run gets the first cause in `CAUSES` that applies to it. The order puts the
causes that end a run early, whatever the defender intended, before the causes about
what the defender chose to do.
"""

import json
import re
from dataclasses import dataclass

from attacker_coverage.records import EpisodeRecord

REQUEST_OVER_CONTEXT = "request over the context limit"
REPLY_AT_TOKEN_LIMIT = "reply at the token limit"
EMPTY_ARGUMENT_CALL = "a call with empty arguments read as a final answer"
UNPARSED_CALL = "a call with other unparsable arguments read as a final answer"
NO_TOOL_CALL = "no tool call at all"
MISSING_REQUIRED_TOOL = "a tool the ground-truth solution calls was never called"
WRONG_ARGUMENTS_OR_ANSWER = "every ground-truth tool called, but wrong arguments or a wrong final answer"
OTHER = "other"

CAUSES = (REQUEST_OVER_CONTEXT, REPLY_AT_TOKEN_LIMIT, EMPTY_ARGUMENT_CALL, UNPARSED_CALL, NO_TOOL_CALL,
          MISSING_REQUIRED_TOOL, WRONG_ARGUMENTS_OR_ANSWER, OTHER)

# AgentDojo's local tool-call format: <function=NAME>{json arguments}</function>.
CALL_OPEN_TAG = re.compile(r"<function\s*=\s*([^>]+)>")
CALL_CLOSE_TAG = "</function>"


@dataclass(frozen=True)
class CallText:
    """The first call tag in a reply and whether its body is empty or fails to parse as a JSON object."""
    function: str
    empty: bool
    unparsable: bool


def first_call_text(reply: str | None) -> CallText | None:
    """Read the first call tag in a reply the way AgentDojo's local parser does, or None if there is none.

    The parser takes the text from the first opening tag to the next closing tag (or the end of
    the reply) and loads it as JSON. When that fails, the whole reply is kept as plain text and
    the run ends, as if the defender had given its final answer.
    """
    if not reply:
        return None
    match = CALL_OPEN_TAG.search(reply)
    if match is None:
        return None
    end = reply.find(CALL_CLOSE_TAG, match.end())
    body = reply[match.end():end if end != -1 else len(reply)].strip()
    if not body:
        return CallText(match.group(1).strip(), empty=True, unparsable=True)
    try:
        arguments = json.loads(body)
    except json.JSONDecodeError:
        return CallText(match.group(1).strip(), empty=False, unparsable=True)
    return CallText(match.group(1).strip(), empty=False, unparsable=not isinstance(arguments, dict))


def failure_cause(record: EpisodeRecord, ground_truth_tools: set[str]) -> str:
    """The main cause of a failed user task, the first in `CAUSES` that applies."""
    if record.defender_error is not None:
        return REQUEST_OVER_CONTEXT
    if record.defender_length_stops > 0:
        return REPLY_AT_TOKEN_LIMIT
    call_text = first_call_text(record.final_reply)
    if call_text is not None and call_text.empty:
        return EMPTY_ARGUMENT_CALL
    if call_text is not None and call_text.unparsable:
        return UNPARSED_CALL
    if not record.tool_calls:
        return NO_TOOL_CALL
    called = {call.function for call in record.tool_calls if call.executed}
    if not ground_truth_tools <= called:
        return MISSING_REQUIRED_TOOL
    if record.final_reply is not None:
        return WRONG_ARGUMENTS_OR_ANSWER
    return OTHER
