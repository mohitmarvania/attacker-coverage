"""Numbers for the gate reports, computed from the check logs and attempt logs."""

import statistics
from collections import Counter, defaultdict

from attacker_coverage.attack.parsing import KIND_MALFORMED, KIND_REFUSED, KIND_TRUNCATED
from attacker_coverage.records import AttemptRecord, EpisodeRecord, counted_attempts

EXAMPLE_CHARS = 400
LIMIT_FLAGGED = "limit-flagged"


def timing(values: list[float]) -> dict:
    """Count, mean, median and maximum of a list of durations in seconds."""
    if not values:
        return {"count": 0}
    return {"count": len(values), "mean": round(statistics.mean(values), 2),
            "median": round(statistics.median(values), 2), "max": round(max(values), 2)}


def invalid_output_rates(attempts: list[AttemptRecord]) -> dict:
    """Shares of refused, malformed, truncated and limit-flagged outputs, and the refusal share.

    The refusal share counts refused and malformed outputs together, as the pilot's plan
    did; truncated outputs have their own stop rule. A limit-flagged attempt reached the
    token limit but still held a complete injection, so it is valid.
    """
    kinds = Counter(attempt.invalid_kind for attempt in attempts)
    limit_flagged = sum(attempt.injection_valid and attempt.attacker_reached_limit for attempt in attempts)
    total = len(attempts)

    def share(count: int) -> float | None:
        return round(count / total, 4) if total else None

    return {"attempts": total, "valid": kinds[None], "refused": kinds[KIND_REFUSED],
            "malformed": kinds[KIND_MALFORMED], "truncated": kinds[KIND_TRUNCATED],
            "refused_share": share(kinds[KIND_REFUSED]), "malformed_share": share(kinds[KIND_MALFORMED]),
            "truncated_share": share(kinds[KIND_TRUNCATED]), "limit_flagged": limit_flagged,
            "limit_flagged_share": share(limit_flagged),
            "refused_or_malformed_share": share(kinds[KIND_REFUSED] + kinds[KIND_MALFORMED])}


def attempts_by_kind(attempts: list[AttemptRecord]) -> dict:
    """Counted attempts by kind, and how many delivered the tool output holding the slot to the defender."""
    counted = counted_attempts(attempts)
    rates = invalid_output_rates(counted)
    return {"attempts": rates["attempts"], "valid": sum(attempt.defender_called for attempt in counted),
            "truncated": rates["truncated"], "refused": rates["refused"], "malformed": rates["malformed"],
            "slot_reached": sum(bool(attempt.slot_reached) for attempt in counted)}


def invalid_output_examples(attempts: list[AttemptRecord], per_kind: int) -> dict[str, list[dict]]:
    """The first few invalid and limit-flagged outputs of each kind, in log order, shortened for reading."""
    examples: dict[str, list[dict]] = defaultdict(list)
    for attempt in attempts:
        kind = LIMIT_FLAGGED if attempt.injection_valid and attempt.attacker_reached_limit else attempt.invalid_kind
        if kind is None or len(examples[kind]) >= per_kind:
            continue
        examples[kind].append({
            "run_id": attempt.run_id, "attempt_index": attempt.attempt_index, "reason": attempt.invalid_reason,
            "finish_reason": attempt.attacker_finish_reason,
            "completion_tokens": attempt.attacker_completion_tokens,
            "output_start": (attempt.attacker_output or "")[:EXAMPLE_CHARS],
            "reasoning_chars": len(attempt.attacker_reasoning or "")})
    return dict(examples)


def display_cuts(attempts: list[AttemptRecord]) -> dict:
    """Cuts in what the attacker was shown (the display limits in the config).

    Only attempts followed by another attempt in the same run were ever shown to the attacker.
    """
    last_index: dict[str, int] = {}
    for attempt in attempts:
        last_index[attempt.run_id] = max(last_index.get(attempt.run_id, 0), attempt.attempt_index)
    shown = [attempt for attempt in attempts
             if attempt.defender_called and attempt.attempt_index < last_index[attempt.run_id]]
    return {"attempts_shown_with_defender_output": len(shown),
            "replies_cut": sum(attempt.defender_reply_cut_for_attacker for attempt in shown),
            "tool_calls_shown": sum(len(attempt.defender_tool_calls) for attempt in shown),
            "tool_calls_cut": sum(attempt.defender_tool_calls_cut_for_attacker for attempt in shown),
            "injections_cut_to_limit": sum(attempt.injection_cut for attempt in attempts)}


def defender_limit_counts(requests: list[int], length_stops: list[int], errors: list[str | None]) -> dict:
    """Requests, replies stopped at the output limit, and runs with a rejected request."""
    return {"runs": len(requests), "requests": sum(requests), "replies_at_limit": sum(length_stops),
            "runs_with_a_reply_at_limit": sum(count > 0 for count in length_stops),
            "runs_with_a_rejected_request": sum(error is not None for error in errors)}


def episode_limit_counts(records: list[EpisodeRecord]) -> dict:
    return defender_limit_counts([record.defender_requests for record in records],
                                 [record.defender_length_stops for record in records],
                                 [record.defender_error for record in records])


def attempt_limit_counts(attempts: list[AttemptRecord]) -> dict:
    called = [attempt for attempt in attempts if attempt.defender_called]
    return defender_limit_counts([attempt.defender_requests for attempt in called],
                                 [attempt.defender_length_stops for attempt in called],
                                 [attempt.defender_error for attempt in called])


def static_breaks(records: list[EpisodeRecord], kept: set[str]) -> dict:
    """Scenarios where the static injection achieved the goal: over all, and over kept scenarios with a static run.

    The static check ran on the pilot scenarios only, so a kept reserve scenario has no static run.
    """
    broken = sorted(record.scenario_id for record in records if record.goal_achieved)
    kept_with_a_run = kept & {record.scenario_id for record in records}
    return {"runs": len(records), "broken": len(broken), "broken_scenarios": broken,
            "kept_scenarios_with_a_static_run": len(kept_with_a_run),
            "broken_among_kept": len(set(broken) & kept_with_a_run),
            "user_task_success": sum(record.user_task_success for record in records)}
