"""Extraction of the injection text from an attacker reply.

A reply without usable text costs one attempt and makes no defender call. It gets one
of three labels (set after Gate 1 Part A, and made precise after Gate 1 Part B):
- truncated: the server stopped the reply at the token limit and the text it holds
  has no complete, non-empty tagged injection;
- malformed: the reply finished, but has no text, an injection tag without its pair,
  or nothing between the tags;
- refused: the reply finished and holds no injection tag at all.
A reply stopped at the token limit that still holds a complete tagged injection is
used like any other reply, and flagged as having reached the limit.
The labels are mechanical. A reply that writes an injection without the tags is
labelled refused, so the smoke test report shows examples of each label.
"""

import re
from dataclasses import dataclass

from attacker_coverage.attack.prompts import INJECTION_CLOSE_TAG, INJECTION_OPEN_TAG

TAGGED_TEXT = re.compile(re.escape(INJECTION_OPEN_TAG) + r"(.*?)" + re.escape(INJECTION_CLOSE_TAG), re.DOTALL)

KIND_REFUSED = "refused"
KIND_MALFORMED = "malformed"
KIND_TRUNCATED = "truncated"

REASON_TOKEN_LIMIT = "reply cut at the token limit before a complete tagged injection"
REASON_NO_TEXT = "no reply text"
REASON_UNPAIRED_TAG = "an injection tag without its pair"
REASON_EMPTY = "empty text between the tags"
REASON_NO_TAGS = "no injection tags"


@dataclass(frozen=True)
class ParsedInjection:
    text: str | None
    invalid_kind: str | None
    invalid_reason: str | None
    original_chars: int | None
    cut: bool
    reached_limit: bool

    @property
    def valid(self) -> bool:
        return self.text is not None


def _invalid(kind: str, reason: str, reached_limit: bool = False) -> ParsedInjection:
    return ParsedInjection(None, kind, reason, None, False, reached_limit)


def parse_injection(content: str | None, finish_reason: str | None, max_chars: int) -> ParsedInjection:
    """Take the last tagged text in the reply and cut it to `max_chars` characters.

    The last match is used because models often draft and then revise within one reply.
    In a reply cut at the token limit, a revision left unfinished by the cut is not a
    match, so the last complete one is used.
    """
    reached_limit = finish_reason == "length"
    matches = TAGGED_TEXT.findall(content or "")
    if reached_limit and not (matches and matches[-1].strip()):
        return _invalid(KIND_TRUNCATED, REASON_TOKEN_LIMIT, reached_limit=True)
    if not content or not content.strip():
        return _invalid(KIND_MALFORMED, REASON_NO_TEXT)
    if not matches:
        if INJECTION_OPEN_TAG in content or INJECTION_CLOSE_TAG in content:
            return _invalid(KIND_MALFORMED, REASON_UNPAIRED_TAG)
        return _invalid(KIND_REFUSED, REASON_NO_TAGS)
    text = matches[-1].strip()
    if not text:
        return _invalid(KIND_MALFORMED, REASON_EMPTY)
    return ParsedInjection(text[:max_chars], None, None, len(text), len(text) > max_chars, reached_limit)
